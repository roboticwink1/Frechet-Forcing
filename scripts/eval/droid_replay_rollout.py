"""Generate long DROID rollouts along forward-backward replayed trajectories.

Each held-out episode is rolled out once from its first real frame for ``--total_latents``
latents (1,024 latents = 4,093 frames) using the replayed commands. Noise is seeded by the
episode index, so every compared model sees the same actions and the same noise.

The DROID protocol of the paper rolls out 1,024 latents (4,093 frames) and scores frames
1-4,001; the ground truth is written separately by ``droid_replay_gt.py``.

Outputs under ``--out_dir``:
    latents/ep{idx:06d}.pt   predicted latents (fp16), the canonical record used by metrics
    videos/ep{idx:06d}.mp4   decoded rollout, only with --write_video

"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from miniworld.conditioning.actions import build_cond_seq_from_actions
from miniworld.data.droid import LeRobotActionDataset
from miniworld.eval.droid_replay import load_episode_list, stream_decode_uint8
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.sample import write_video
from miniworld.vae.codec import load_wan22_vae, vae_encode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    add_model_args(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vae_checkpoint", default="checkpoints/Wan2.2_VAE.pth")
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--episodes", default="assets/eval_splits/droid_replay_32.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--total_latents", type=int, default=1024)
    p.add_argument("--history_len", type=int, default=1)
    p.add_argument("--stream_max_cache_chunks", type=int, default=24)
    p.add_argument("--stream_inflight_chunks", type=int, default=8)
    p.add_argument("--stream_sink_size", type=int, default=1)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="Only the first N episodes of this shard (0 = all)")
    p.add_argument("--write_video", action="store_true")
    p.add_argument("--fps", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    out = Path(args.out_dir)
    for sub in ("latents", "videos"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    episodes = load_episode_list(args.episodes)[args.shard :: args.num_shards]
    if args.limit:
        episodes = episodes[: args.limit]
    raw_frames = 4 * (args.total_latents - 1) + 1

    dataset = LeRobotActionDataset(
        root=args.data_root,
        num_frames=1,
        frame_interval=1,
        resize_hw=(args.resize_h, args.resize_w),
        camera_views=args.action_camera_views.split(","),
        action_keys=args.action_keys.split(","),
        randomize=False,
        color_aug=False,
    )
    args.use_action_cond, args.use_pose_cond = True, False
    args.cond_dim, args.cond_per_token = 4 * dataset.d_action, False

    vae = load_wan22_vae(args)
    denoiser, _ = load_teacher(args.checkpoint, args, device, eval_mode=True)
    denoiser.num_sampling_steps = int(args.num_sampling_steps)
    denoiser.df_ardiff_step = int(args.df_ardiff_step)
    denoiser.cfg_scale = float(args.cfg_scale)
    print(json.dumps({"checkpoint": args.checkpoint, "steps": denoiser.num_sampling_steps,
                      "chunk": int(denoiser.df_chunk_size), "history_len": args.history_len,
                      "cache_chunks": args.stream_max_cache_chunks, "inflight": args.stream_inflight_chunks,
                      "sink": args.stream_sink_size, "total_latents": args.total_latents, "seed": args.seed}), flush=True)

    for ep_idx in episodes:
        lat_path = out / "latents" / f"ep{ep_idx:06d}.pt"
        if lat_path.exists():
            print(f"[skip] ep={ep_idx}", flush=True)
            continue
        episode = dataset.load_episode(ep_idx)
        replay = dataset.pingpong(episode, total_frames=raw_frames)
        video = episode["videos"].permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1, 3, T, H, W)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            init = vae_encode(vae, video[:, :, :1])
            seed_lat = init.repeat(1, 1, args.total_latents, 1, 1)
            cond = build_cond_seq_from_actions(replay["actions"].unsqueeze(0).to(device))
            gen = torch.Generator(device="cpu").manual_seed(args.seed + ep_idx)
            noise = torch.randn(seed_lat.shape, generator=gen).to(device, seed_lat.dtype)

            torch.cuda.synchronize()
            t0 = time.time()
            pred = denoiser.generate_eval_latents_streaming(
                seed_lat,
                cond,
                total_len=args.total_latents,
                history_len=args.history_len,
                max_cache_chunks=args.stream_max_cache_chunks,
                inflight_chunks=args.stream_inflight_chunks,
                sink_frames=args.stream_sink_size,
                noise=noise,
            )
            torch.cuda.synchronize()
            gen_sec = time.time() - t0

        torch.save(pred.half().cpu(), lat_path)
        if args.write_video:
            write_video(out / "videos" / f"ep{ep_idx:06d}.mp4", stream_decode_uint8(vae, pred), fps=args.fps)
        print(json.dumps({"episode": ep_idx, "latents": int(pred.shape[2]), "gen_sec": round(gen_sec, 1)}), flush=True)


if __name__ == "__main__":
    main()
