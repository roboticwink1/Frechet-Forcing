"""Long-horizon DROID rollout benchmark using streaming KV-cached AR-diffusion."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import resize

from miniworld.conditioning.actions import build_cond_seq_from_actions
from miniworld.data.droid import COMMAND_LEAD
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.sample import write_video
from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, vae_encode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    add_model_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vae_checkpoint", default=os.environ.get("VAE_CKPT", "checkpoints/Wan2.2_VAE.pth"))
    p.add_argument("--data_root", default=os.environ.get("DROID_DATA_ROOT", "data/droid"))
    p.add_argument("--episode_from", type=int, default=55000, help="Held-out split starts here")
    p.add_argument("--num_clips", type=int, default=4, help="Long episodes to sample")
    p.add_argument(
        "--horizons_sec",
        default="16,60,120",
        help="Comma-separated target rollout lengths in seconds (at 16 fps)",
    )
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--history_len", type=int, default=1)
    p.add_argument("--stream_max_cache_chunks", type=int, default=24)
    p.add_argument("--stream_inflight_chunks", type=int, default=8)
    p.add_argument("--stream_sink_size", type=int, default=1)
    p.add_argument("--decode_chunk_latents", type=int, default=8)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tag", default="model")
    p.add_argument(
        "--side_by_side_gt",
        action="store_true",
        help="Also save [GT | Pred] videos over the real episode length",
    )
    return p.parse_args()


def find_long_episodes(data_root: str, episode_from: int, min_frames: int, limit: int):
    parquet_files = sorted(glob.glob(os.path.join(data_root, "data", "chunk-*", "episode_*.parquet")))
    chosen = []
    for p in parquet_files:
        ep_idx = int(os.path.basename(p).split("_")[1].split(".")[0])
        if ep_idx < episode_from:
            continue
        df = pd.read_parquet(p, columns=["action.cartesian_position", "action.gripper_position"])
        if len(df) >= min_frames + COMMAND_LEAD:
            chunk = os.path.basename(os.path.dirname(p))
            vid = os.path.join(
                data_root, "videos", chunk, "observation.images.exterior_image_1_left", f"episode_{ep_idx:06d}.mp4"
            )
            if os.path.exists(vid):
                chosen.append((ep_idx, len(df), p, vid))
                if len(chosen) >= limit:
                    break
    return chosen


def load_episode_prefix(
    parquet_path: str, video_path: str, raw_frames: int, resize_h: int, resize_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load up to ``raw_frames`` of video and aligned actions from a DROID episode."""
    df = pd.read_parquet(parquet_path)
    max_avail = len(df) - COMMAND_LEAD
    take = min(raw_frames, max_avail)
    pos = np.stack(df["action.cartesian_position"].values[COMMAND_LEAD : COMMAND_LEAD + take])
    grip = np.stack(df["action.gripper_position"].values[COMMAND_LEAD : COMMAND_LEAD + take])
    if grip.ndim == 1:
        grip = grip[:, None]
    act = torch.from_numpy(np.concatenate([pos, grip], axis=-1)).float()

    frames = iio.imread(video_path, plugin="pyav")[:take]
    vid = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    vid = resize(vid, [resize_h, resize_w], antialias=True)
    vid = (vid / 255.0) * 2.0 - 1.0
    vid = vid.permute(0, 2, 3, 1).contiguous()
    return vid, act


def tile_actions_back_and_forth(actions: torch.Tensor, target_raw_frames: int) -> torch.Tensor:
    """Extend an action trajectory to ``target_raw_frames`` by palindrome tiling."""
    if actions.shape[0] >= target_raw_frames:
        return actions[:target_raw_frames]
    rev = actions.flip(0)
    cycle = torch.cat([actions, rev[1:-1]], dim=0) if actions.shape[0] > 2 else actions
    reps = (target_raw_frames + cycle.shape[0] - 1) // cycle.shape[0]
    return cycle.repeat(reps, 1)[:target_raw_frames]


@torch.no_grad()
def stream_decode_uint8(vae, latents: torch.Tensor, chunk: int = 8) -> np.ndarray:
    """Stream-decode ``(1, C, T_lat, H, W)`` to ``(T_rgb, H, W, 3)`` uint8."""
    dec = StreamingVAEDecoder(vae)
    dec.begin()
    outs = []
    try:
        for s in range(0, latents.shape[2], chunk):
            rgb = dec.step(latents[:1, :, s : s + chunk].float())[0]
            u8 = ((rgb.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
            outs.append(u8)
    finally:
        dec.end()
    return np.concatenate(outs, axis=0)


def per_second_quality(frames_u8: np.ndarray, fps: int = 16) -> list[dict]:
    """Compute per-second spatial std, Laplacian sharpness, and frame-to-frame motion."""
    f = frames_u8.astype(np.float32) / 255.0
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.6 * 0.0 + 0.114 * f[..., 2]
    lap = (
        4 * luma[:, 1:-1, 1:-1]
        - luma[:, :-2, 1:-1]
        - luma[:, 2:, 1:-1]
        - luma[:, 1:-1, :-2]
        - luma[:, 1:-1, 2:]
    )
    lap_rms = np.sqrt((lap ** 2).mean(axis=(1, 2)))
    std = f.std(axis=(1, 2)).mean(axis=-1)
    mean_rgb = f.mean(axis=(1, 2))
    motion = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))
    motion = np.concatenate([[0.0], motion])

    rows = []
    n_sec = max(1, frames_u8.shape[0] // fps)
    for sec in range(n_sec):
        s, e = sec * fps, min((sec + 1) * fps, frames_u8.shape[0])
        rows.append(
            {
                "sec": sec + 1,
                "lap_rms": float(lap_rms[s:e].mean()),
                "spatial_std": float(std[s:e].mean()),
                "motion": float(motion[s:e].mean()),
                "r": float(mean_rgb[s:e, 0].mean()),
                "g": float(mean_rgb[s:e, 1].mean()),
                "b": float(mean_rgb[s:e, 2].mean()),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons_sec = sorted(int(s) for s in args.horizons_sec.split(",") if s.strip())
    max_sec = max(horizons_sec)
    max_rgb_frames = max_sec * int(args.fps) + 1
    max_lat_frames = ((max_rgb_frames - 1) // 4 + 1 + 1) // 2 * 2
    max_raw_needed = 4 * (max_lat_frames - 1) + 1

    args.use_action_cond = True
    args.use_pose_cond = False
    args.cond_dim = 28
    args.cond_per_token = False

    vae = load_wan22_vae(args)
    denoiser, _ = load_teacher(args.checkpoint, args, device, eval_mode=True)
    denoiser.num_sampling_steps = int(args.num_sampling_steps)
    denoiser.df_ardiff_step = int(args.df_ardiff_step)
    denoiser.cfg_scale = float(args.cfg_scale)

    episodes = find_long_episodes(args.data_root, args.episode_from, min_frames=640, limit=args.num_clips)
    print(f"[LongDROID] found {len(episodes)} long held-out episodes: {[(e[0], e[1]) for e in episodes]}", flush=True)

    report = {"tag": args.tag, "checkpoint": args.checkpoint, "horizons_sec": horizons_sec, "clips": []}

    for clip_i, (ep_idx, ep_len, pq_path, vid_path) in enumerate(episodes):
        vid, act = load_episode_prefix(pq_path, vid_path, max_raw_needed, args.resize_h, args.resize_w)
        real_raw_len = vid.shape[0]
        act_ext = tile_actions_back_and_forth(act, max_raw_needed)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            init_vid = vid[:5].unsqueeze(0).to(device)
            init_lat = vae_encode(vae, init_vid.permute(0, 4, 1, 2, 3).contiguous())
            gt_seed = init_lat[:, :, :1].repeat(1, 1, max_lat_frames, 1, 1)
            cond_seq = build_cond_seq_from_actions(act_ext.unsqueeze(0).to(device))[:, :max_lat_frames]

        g = torch.Generator(device="cpu").manual_seed(args.seed + clip_i)
        noise = torch.randn(gt_seed.shape, generator=g).to(device, gt_seed.dtype)

        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred_lat = denoiser.generate_eval_latents_streaming(
                gt_seed,
                cond_seq,
                total_len=max_lat_frames,
                history_len=int(args.history_len),
                max_cache_chunks=int(args.stream_max_cache_chunks),
                inflight_chunks=int(args.stream_inflight_chunks),
                sink_frames=int(args.stream_sink_size),
                noise=noise,
            )
        torch.cuda.synchronize()
        gen_sec = time.time() - t0

        frames_u8 = stream_decode_uint8(vae, pred_lat, chunk=int(args.decode_chunk_latents))
        gt_u8 = ((vid.clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).numpy()
        gt_curve = per_second_quality(gt_u8, fps=int(args.fps))
        pred_curve = per_second_quality(frames_u8, fps=int(args.fps))

        for h_sec in horizons_sec:
            n_f = min(h_sec * int(args.fps), frames_u8.shape[0])
            out_mp4 = out_dir / f"{args.tag}_ep{ep_idx:06d}_{h_sec}s.mp4"
            write_video(out_mp4, frames_u8[:n_f], fps=int(args.fps))

        if args.side_by_side_gt:
            n_real = min(real_raw_len, frames_u8.shape[0])
            panel = np.concatenate([gt_u8[:n_real], frames_u8[:n_real]], axis=2)
            write_video(out_dir / f"{args.tag}_ep{ep_idx:06d}_gt_vs_pred_{n_real // args.fps}s.mp4", panel, fps=int(args.fps))

        buckets = {}
        for h_sec in horizons_sec:
            sub = [r for r in pred_curve if r["sec"] <= h_sec]
            tail = sub[-4:] if len(sub) >= 4 else sub
            gt_ref = gt_curve[: min(len(gt_curve), 16)]
            gt_lap = float(np.mean([r["lap_rms"] for r in gt_ref]))
            gt_std = float(np.mean([r["spatial_std"] for r in gt_ref]))
            buckets[f"{h_sec}s"] = {
                "tail_lap_ratio": float(np.mean([r["lap_rms"] for r in tail]) / max(gt_lap, 1e-8)),
                "tail_std_ratio": float(np.mean([r["spatial_std"] for r in tail]) / max(gt_std, 1e-8)),
                "tail_motion": float(np.mean([r["motion"] for r in tail])),
            }

        clip_rec = {
            "episode": ep_idx,
            "real_frames": real_raw_len,
            "gen_latents": max_lat_frames,
            "gen_rgb_frames": int(frames_u8.shape[0]),
            "wall_sec": gen_sec,
            "fps_achieved": float(frames_u8.shape[0] / max(gen_sec, 1e-6)),
            "buckets": buckets,
            "per_second": pred_curve,
            "gt_per_second": gt_curve,
        }
        report["clips"].append(clip_rec)
        print(
            f"[LongDROID {args.tag}] ep={ep_idx} ({real_raw_len}f real -> {frames_u8.shape[0]}f gen in {gen_sec:.1f}s, "
            f"{clip_rec['fps_achieved']:.1f} fps) buckets={buckets}",
            flush=True,
        )

    summary_buckets = {}
    for h_sec in horizons_sec:
        key = f"{h_sec}s"
        summary_buckets[key] = {
            m: float(np.mean([c["buckets"][key][m] for c in report["clips"]]))
            for m in ("tail_lap_ratio", "tail_std_ratio", "tail_motion")
        }
    report["summary"] = summary_buckets
    out_json = out_dir / f"summary_{args.tag}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[LongDROID {args.tag}] SUMMARY: {json.dumps(summary_buckets, indent=2)} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
