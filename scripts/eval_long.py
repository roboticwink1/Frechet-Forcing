#!/usr/bin/env python3
"""Long-horizon (16s / 30s / 60s) evaluation on RE10K or Sekai.

Also reports brightness and chunk-boundary flicker. Pass ``--clip_weights`` for
holdout CLIP-FD. The 4,000-frame DROID reversal replay and the Sekai turn forks
live in ``scripts/eval_paper_droid.py`` and ``scripts/eval_paper_sekai.py``.
"""

from __future__ import annotations

import argparse
from typing import List, Optional, Tuple

import torch
from einops import rearrange

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.eval.fvd import DEFAULT_I3D_PATH
from miniworld.eval.long_horizon import EvalSpec, evaluate_long_horizon
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.sample import build_dataset as build_sample_dataset
from miniworld.sample import resolve_conditioning
from miniworld.vae.codec import load_wan22_vae, print0, vae_encode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("MiniWorld long-horizon evaluation")
    add_model_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vae_checkpoint", required=True)
    p.add_argument("--dataset", choices=["re10k", "sekai", "droid"], default="sekai")
    p.add_argument("--data_root", required=True)
    p.add_argument("--pose_dir", default=None)
    p.add_argument("--dataset_filter_cache_dir", default=None)
    p.add_argument("--output_json", required=True)

    p.add_argument("--num_eval_clips", type=int, default=16)
    p.add_argument("--total_latent_frames", type=int, default=64, help="64~16s, 120~30s, 240~60s")
    p.add_argument("--history_len", type=int, default=1)
    p.add_argument("--fps", type=float, default=16.0)
    p.add_argument("--bucket_seconds", default="4,8,16,30,60")
    p.add_argument("--stream_max_cache_chunks", type=int, default=24)
    p.add_argument("--stream_inflight_chunks", type=int, default=8)
    p.add_argument("--stream_sink_size", type=int, default=1)
    p.add_argument("--decode_chunk_latents", type=int, default=2)
    p.add_argument("--compute_fvd", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--i3d_weights", default=DEFAULT_I3D_PATH)
    p.add_argument("--paper_metrics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--paper_bins", default="1,64,128,256,448,750,1001")
    p.add_argument("--clip_weights", default=None, help="CLIP ViT-B/16 weights for holdout CLIP-FD")
    p.add_argument("--clip_ref", default=None, help="npz with mu, sigma; omit to use these clips' own frames")
    p.add_argument("--embed_stride", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def prepare_eval_items(
    args: argparse.Namespace, vae, device: torch.device
) -> List[Tuple[str, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    args.total_len = args.total_latent_frames
    args.latent_frames = args.total_latent_frames
    num_raw_frames = 4 * (args.total_latent_frames - 1) + 1
    dataset = build_sample_dataset(args, num_raw_frames)
    resolve_conditioning(args, dataset)

    n = min(args.num_eval_clips, len(dataset))
    stride = max(len(dataset) // max(n, 1), 1)
    indices = [i * stride for i in range(n)]

    items: List[Tuple[str, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
    for k, idx in enumerate(indices):
        sample = dataset[idx]
        videos = sample["videos"].unsqueeze(0).to(device)
        poses = sample["poses"].unsqueeze(0).to(device) if "poses" in sample else None
        actions = sample["actions"].unsqueeze(0).to(device) if "actions" in sample else None
        video_cf = rearrange(videos, "b t h w c -> b c t h w").contiguous()
        gt_lat = vae_encode(vae, video_cf)
        _, _, t_lat, h_lat, w_lat = gt_lat.shape
        cond_seq = build_cond_seq_for_batch(
            cfg=ConditioningConfig(args.use_pose_cond, args.use_action_cond, args.pose_enc_freq),
            poses=poses,
            actions=actions,
            t_latent=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
        )
        gt_rgb_01 = ((videos[0].detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 3, 1, 2).cpu()
        items.append((f"{args.dataset}_{idx:05d}", gt_lat.cpu(), cond_seq.cpu(), gt_rgb_01))
        print0(f"[Prep {k + 1}/{n}] idx={idx} T_lat={t_lat} T_rgb={gt_rgb_01.shape[0]}")
    return items


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae = load_wan22_vae(args)
    items = prepare_eval_items(args, vae, device)

    denoiser, _ = load_teacher(args.checkpoint, args, device, eval_mode=True)
    denoiser.num_sampling_steps = int(args.num_sampling_steps)
    denoiser.df_ardiff_step = int(args.df_ardiff_step)
    denoiser.cfg_scale = float(args.cfg_scale)

    def sample_fn(gt_lat: torch.Tensor, cond_seq: torch.Tensor, total_lat: int, hist_lat: int) -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            return denoiser.generate_eval_latents_streaming(
                gt_lat,
                cond_seq,
                total_len=total_lat,
                history_len=hist_lat,
                max_cache_chunks=args.stream_max_cache_chunks,
                inflight_chunks=args.stream_inflight_chunks,
                sink_frames=args.stream_sink_size,
            )

    buckets = [float(x) for x in args.bucket_seconds.split(",") if x.strip()]
    spec = EvalSpec(
        total_latent_frames=args.total_latent_frames,
        history_latent_frames=args.history_len,
        fps=args.fps,
        bucket_seconds=buckets,
        compute_fvd_flag=args.compute_fvd,
        i3d_weights=args.i3d_weights,
        decode_chunk_latents=args.decode_chunk_latents,
        compute_paper=args.paper_metrics,
        paper_bins=args.paper_bins,
        clip_weights=args.clip_weights,
        clip_ref=args.clip_ref,
        embed_stride=args.embed_stride,
    )
    summary = evaluate_long_horizon(
        vae=vae,
        sample_fn=sample_fn,
        eval_items=items,
        spec=spec,
        device=device,
        output_json=args.output_json,
    )
    print0(
        f"[LongEval DONE] overall={summary.metrics['overall']} "
        f"fvd={summary.fvd_overall} avg_sample={summary.avg_sample_sec:.2f}s"
    )


if __name__ == "__main__":
    main()
