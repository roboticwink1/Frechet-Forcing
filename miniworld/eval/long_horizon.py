"""Long-horizon rollout evaluation harness (16s / 30s / 60s)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from miniworld.eval.fvd import (
    DEFAULT_I3D_PATH,
    FVD_CLIP_FRAMES,
    compute_fvd,
    extract_i3d_features,
    load_i3d,
)
from miniworld.eval.metrics import FrameMetrics, MetricSuite, aggregate_metrics
from miniworld.eval.paper import (
    aligned_row,
    format_summary,
    parse_latent_bins,
    summarise_aligned,
)
from miniworld.vae.codec import StreamingVAEDecoder, print0


DEFAULT_BUCKET_SECONDS: List[float] = [4.0, 8.0, 16.0, 30.0, 60.0]


@dataclass
class EvalSpec:
    """Parameters of a long-horizon evaluation run."""

    total_latent_frames: int = 64
    history_latent_frames: int = 1
    fps: float = 16.0
    fvd_clip_frames: int = FVD_CLIP_FRAMES
    fvd_stride_frames: int = FVD_CLIP_FRAMES
    bucket_seconds: List[float] = field(default_factory=lambda: list(DEFAULT_BUCKET_SECONDS))
    compute_fvd_flag: bool = True
    i3d_weights: str = DEFAULT_I3D_PATH
    decode_chunk_latents: int = 2
    compute_paper: bool = True
    paper_bins: str = "1,64,128,256,448,750,1001"
    clip_weights: Optional[str] = None
    clip_ref: Optional[str] = None
    embed_stride: int = 8


@torch.no_grad()
def decode_latents_streaming_01(
    vae, latents: torch.Tensor, chunk_latents: int = 2
) -> torch.Tensor:
    """Decode ``(1, C, T_lat, h, w)`` latents into ``(T_rgb, 3, H, W)`` in ``[0, 1]`` on CPU."""
    assert latents.shape[0] == 1, f"expected B=1, got {latents.shape[0]}"
    decoder = StreamingVAEDecoder(vae)
    decoder.begin()
    rgb_chunks: List[torch.Tensor] = []
    t_lat = latents.shape[2]
    try:
        for start in range(0, t_lat, chunk_latents):
            sub = latents[:, :, start : start + chunk_latents]
            rgb = decoder.step(sub)
            rgb_01 = ((rgb[0].detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 0, 2, 3)
            rgb_chunks.append(rgb_01.cpu())
    finally:
        decoder.end()
    return torch.cat(rgb_chunks, dim=0)


def _slice_fvd_windows(
    frames_01: torch.Tensor, clip_len: int = FVD_CLIP_FRAMES, stride: int = FVD_CLIP_FRAMES
) -> List[torch.Tensor]:
    t = frames_01.shape[0]
    windows: List[torch.Tensor] = []
    for s in range(0, max(t - clip_len + 1, 0), stride):
        windows.append(frames_01[s : s + clip_len])
    return windows


@dataclass
class LongEvalSummary:
    metrics: Dict[str, object]
    fvd_overall: Optional[float]
    fvd_by_window: Dict[str, float]
    wall_time_sec: float
    avg_sample_sec: float
    paper: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "metrics": self.metrics,
            "fvd_overall": self.fvd_overall,
            "fvd_by_window": self.fvd_by_window,
            "wall_time_sec": self.wall_time_sec,
            "avg_sample_sec": self.avg_sample_sec,
            "paper": self.paper,
        }


SampleFn = Callable[[torch.Tensor, torch.Tensor, int, int], torch.Tensor]


@torch.no_grad()
def evaluate_long_horizon(
    *,
    vae,
    sample_fn: SampleFn,
    eval_items: Sequence[Tuple[str, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    spec: EvalSpec,
    device: torch.device,
    output_json: Optional[str] = None,
) -> LongEvalSummary:
    """Run ``sample_fn`` on every item and aggregate PSNR/SSIM/LPIPS/FVD."""
    suite = MetricSuite(device=device)
    i3d = load_i3d(spec.i3d_weights, device=device) if spec.compute_fvd_flag else None
    clip_net = None
    ref_gauss = None
    if spec.compute_paper and spec.clip_weights:
        from miniworld.posttrain.fd_loss import build_local_vit

        built = build_local_vit("clip_b16", spec.clip_weights, device)
        clip_net = (built[0], built[2], built[3], built[4])
    if spec.compute_paper and spec.clip_ref:
        blob = np.load(spec.clip_ref)
        ref_gauss = (blob["mu"], blob["sigma"])

    records: List[FrameMetrics] = []
    paper_rows: List[dict] = []
    real_windows_by_slot: Dict[int, List[torch.Tensor]] = {}
    fake_windows_by_slot: Dict[int, List[torch.Tensor]] = {}
    sample_times: List[float] = []
    t_start = time.time()

    skip_rgb = 1 + 4 * max(spec.history_latent_frames - 1, 0)

    for idx, (clip_id, gt_latents, cond_seq, gt_rgb_01) in enumerate(eval_items):
        gt_lat_dev = gt_latents.to(device)
        cond_dev = cond_seq.to(device)
        total_lat = min(spec.total_latent_frames, gt_lat_dev.shape[2], cond_dev.shape[1])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        pred_lat = sample_fn(gt_lat_dev, cond_dev, total_lat, spec.history_latent_frames)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sample_times.append(time.time() - t0)

        pred_rgb_01 = decode_latents_streaming_01(
            vae, pred_lat[:, :, :total_lat], chunk_latents=spec.decode_chunk_latents
        )
        if gt_rgb_01 is None:
            gt_rgb_01 = decode_latents_streaming_01(
                vae, gt_lat_dev[:, :, :total_lat], chunk_latents=spec.decode_chunk_latents
            )

        t_common = min(pred_rgb_01.shape[0], gt_rgb_01.shape[0])
        pred_rgb_01 = pred_rgb_01[:t_common]
        gt_rgb_01 = gt_rgb_01[:t_common]

        rec = suite.evaluate_pair(clip_id, pred_rgb_01, gt_rgb_01)
        records.append(rec)
        if spec.compute_paper:
            paper_rows.append(aligned_row(
                pred_rgb_01, gt_rgb_01, clip_net=clip_net, stride=spec.embed_stride,
            ))

        if i3d is not None:
            r_wins = _slice_fvd_windows(gt_rgb_01, spec.fvd_clip_frames, spec.fvd_stride_frames)
            f_wins = _slice_fvd_windows(pred_rgb_01, spec.fvd_clip_frames, spec.fvd_stride_frames)
            for slot, (rw, fw) in enumerate(zip(r_wins, f_wins)):
                real_windows_by_slot.setdefault(slot, []).append(rw)
                fake_windows_by_slot.setdefault(slot, []).append(fw)

        print0(
            f"[LongEval {idx + 1}/{len(eval_items)}] {clip_id} "
            f"T_rgb={t_common} sample={sample_times[-1]:.2f}s "
            f"PSNR={rec.psnr[skip_rgb:].mean():.2f} "
            f"SSIM={rec.ssim[skip_rgb:].mean():.3f} "
            f"LPIPS={rec.lpips[skip_rgb:].mean():.3f}"
        )

    metrics = aggregate_metrics(
        records,
        fps=spec.fps,
        bucket_seconds=spec.bucket_seconds,
        skip_context_frames=skip_rgb,
    )

    fvd_overall: Optional[float] = None
    fvd_by_window: Dict[str, float] = {}
    if i3d is not None and real_windows_by_slot:
        all_real: List[np.ndarray] = []
        all_fake: List[np.ndarray] = []
        for slot in sorted(real_windows_by_slot.keys()):
            r_stack = torch.stack(real_windows_by_slot[slot], dim=0)
            f_stack = torch.stack(fake_windows_by_slot[slot], dim=0)
            r_feat = extract_i3d_features(i3d, r_stack)
            f_feat = extract_i3d_features(i3d, f_stack)
            all_real.append(r_feat)
            all_fake.append(f_feat)
            if r_feat.shape[0] >= 2:
                s_sec = (slot * spec.fvd_stride_frames) / spec.fps
                e_sec = (slot * spec.fvd_stride_frames + spec.fvd_clip_frames) / spec.fps
                fvd_by_window[f"{s_sec:.1f}s-{e_sec:.1f}s"] = compute_fvd(r_feat, f_feat)
        cat_r = np.concatenate(all_real, axis=0)
        cat_f = np.concatenate(all_fake, axis=0)
        if cat_r.shape[0] >= 2:
            fvd_overall = compute_fvd(cat_r, cat_f)

    paper: Dict[str, object] = {}
    if paper_rows:
        paper = summarise_aligned(
            paper_rows, parse_latent_bins(spec.paper_bins), stride=spec.embed_stride, ref=ref_gauss,
        )
        print0(format_summary(
            "paper",
            paper,
            ("psnr", "clip_fd", "real_clip_fd", "sharp", "luma", "luma_half", "flick_chunk", "real_flick_chunk"),
        ))

    summary = LongEvalSummary(
        metrics=metrics,
        fvd_overall=fvd_overall,
        fvd_by_window=fvd_by_window,
        wall_time_sec=time.time() - t_start,
        avg_sample_sec=float(np.mean(sample_times)) if sample_times else 0.0,
        paper=paper,
    )

    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary.to_dict(), f, indent=2)
        print0(f"[LongEval] wrote summary -> {output_json}")

    return summary
