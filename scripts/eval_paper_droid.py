#!/usr/bin/env python3
"""DROID reversal-replay evaluation: PSNR, holdout CLIP-FD, brightness, flicker.

Each held-out episode is commanded forwards, backwards, forwards, ... out to
1024 latents (4093 frames). A 360-frame episode changes direction 11 times on
that horizon. The published last bin is frames 2997-4001; the paper's Fréchet
Forcing checkpoint stays above 21.5 dB there.

CLIP-FD compares every 8th generated frame with CLIP ViT-B/16 against all
reconstructions of the evaluated episodes (embedded every 2nd frame). ``real_clip_fd``
is the same distance for the replayed ground truth, the floor at that count.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from einops import rearrange

from miniworld.conditioning.actions import build_cond_seq_from_actions
from miniworld.data.droid import COMMAND_LEAD, LeRobotActionDataset
from miniworld.eval.fvd import DEFAULT_I3D_PATH, load_i3d
from miniworld.eval.paper import (
    DROID_COLUMNS,
    DROID_LATENTS,
    DROID_REF_STRIDE,
    EMBED_STRIDE,
    PAPER_BIN_SPEC,
    count_reversals,
    decode_latents_01,
    embed_strided,
    format_summary,
    i3d_window_features,
    laplacian_energy,
    luma_series,
    parse_latent_bins,
    rgb_len,
    select_reversible_episodes,
    summarise_droid,
    block_change,
)
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.posttrain.fd_loss import build_local_vit
from miniworld.posttrain.staircase_rollout import staircase_rollout
from miniworld.sample import write_video
from miniworld.vae.codec import load_wan22_vae, print0, vae_encode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="name=path pairs")
    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--clip_checkpoint", required=True)
    parser.add_argument("--i3d", default=DEFAULT_I3D_PATH)
    parser.add_argument("--episode_from", type=int, default=55000)
    parser.add_argument("--min_len", type=int, default=240)
    parser.add_argument("--max_len", type=int, default=600)
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--episodes", default="", help="comma-separated episode indices; overrides the filter")
    parser.add_argument(
        "--episodes_file",
        default="",
        help="JSON list of {episode, length, task}. The paper's 32 are assets/droid_episodes_32.json",
    )
    parser.add_argument("--total_len", type=int, default=DROID_LATENTS)
    parser.add_argument("--bins", default=PAPER_BIN_SPEC)
    parser.add_argument("--tail_pad", type=int, default=16)
    parser.add_argument("--command", choices=["action", "state"], default="action")
    parser.add_argument("--reverse_first", action="store_true")
    parser.add_argument("--command_lead", type=int, default=COMMAND_LEAD)
    parser.add_argument("--embed_stride", type=int, default=EMBED_STRIDE)
    parser.add_argument("--save_videos", type=int, default=0)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotActionDataset(
        root=args.data_root,
        num_frames=1,
        frame_interval=1,
        resize_hw=(args.resize_h, args.resize_w),
        camera_views=args.action_camera_views.split(","),
        action_keys=args.action_keys.split(","),
        action_norm="q01q99",
        randomize=False,
        color_aug=False,
    )
    args.use_action_cond = True
    args.use_pose_cond = False
    args.cond_dim = 4 * int(dataset.d_action)
    args.cond_per_token = False

    total = int(args.total_len)
    generated = total + int(args.tail_pad)
    n_rgb = rgb_len(total)
    bins = parse_latent_bins(args.bins)
    if bins[-1] > total:
        raise ValueError(f"last bin edge {bins[-1]} is past --total_len {total}")
    if args.episodes_file:
        listed = json.loads(Path(args.episodes_file).read_text())
        args.episodes = ",".join(str(item["episode"] if isinstance(item, dict) else item) for item in listed)
    episodes = select_reversible_episodes(
        args.data_root,
        episode_from=args.episode_from,
        min_len=args.min_len,
        max_len=args.max_len,
        clips=args.clips,
        episodes=args.episodes,
    )
    if not episodes:
        raise SystemExit("no reversible held-out episodes matched the filter")
    if rank == 0:
        (out_dir / "episodes.json").write_text(json.dumps(episodes, indent=1))
        print0(f"[paper-droid] {len(episodes)} episodes, {n_rgb} scored frames")
    mine = episodes[rank::world]

    vae = load_wan22_vae(args)
    clip_net = build_local_vit("clip_b16", args.clip_checkpoint, device)
    clip = (clip_net[0], clip_net[2], clip_net[3], clip_net[4])
    try:
        i3d = load_i3d(args.i3d, device)
    except FileNotFoundError as exc:
        print0(str(exc))
        i3d = None
    luma_w = torch.tensor((0.299, 0.587, 0.114), device=device).view(1, 3, 1, 1)

    clips = []
    for meta in mine:
        episode = dataset.load_episode(int(meta["episode"]))
        replay = dataset.pingpong(
            episode,
            rgb_len(generated),
            command=args.command,
            reverse_first=args.reverse_first,
            lead=int(args.command_lead),
        )
        index = replay["index"][:n_rgb]
        video = episode["videos"].unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            latents = vae_encode(vae, rearrange(video, "b t h w c -> b c t h w").contiguous())
            context = vae_encode(
                vae,
                rearrange(video[:, int(index[0]):int(index[0]) + 1], "b t h w c -> b c t h w").contiguous(),
            )
        recon = decode_latents_01(vae, latents)
        real = ((video[0].float() + 1) * 0.5).permute(0, 3, 1, 2).contiguous()
        seed = torch.zeros(1, latents.shape[1], generated, latents.shape[3], latents.shape[4], dtype=latents.dtype, device=device)
        seed[:, :, :1] = context
        generator = torch.Generator().manual_seed(int(args.seed) * 100003 + int(meta["episode"]))
        noise = torch.cat([
            torch.randn((1, latents.shape[1], total, latents.shape[3], latents.shape[4]), generator=generator),
            torch.randn((1, latents.shape[1], generated - total, latents.shape[3], latents.shape[4]), generator=generator),
        ], dim=2).to(device, latents.dtype)
        gt = recon[index.to(recon.device)]
        clip_gt, _ = embed_strided(clip, gt, int(args.embed_stride))
        clips.append({
            **meta,
            "z": seed,
            "cond": build_cond_seq_from_actions(replay["actions"].unsqueeze(0)).to(device),
            "noise": noise,
            "index": index,
            "n_reversals": count_reversals(index.numpy()),
            "real_u8": (real * 255).round().to(torch.uint8).cpu(),
            "clip_gt": clip_gt,
            "clip_ref": embed_strided(clip, recon, DROID_REF_STRIDE)[0],
            "i3d_gt": i3d_window_features(i3d, gt) if i3d is not None else None,
            "lap_gt": laplacian_energy(gt).cpu(),
            "luma_gt": (gt * luma_w).sum(1).mean((1, 2)).cpu(),
            "block_gt": block_change(gt),
            "vae_psnr": float((
                -10 * torch.log10((recon - real[:recon.shape[0]]).pow(2).mean((1, 2, 3)).clamp_min(1e-10))
            ).mean()),
        })
        del video, recon, real, gt, episode
        if device.type == "cuda":
            torch.cuda.empty_cache()

    roll = dict(
        history_len=1,
        num_steps=int(args.num_sampling_steps),
        ar_step=int(args.df_ardiff_step),
        inflight_chunks=8,
        max_cache_chunks=24,
        sink_frames=1,
        grad_outer_steps=0,
    )
    results = {}
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        model, _ = load_teacher(path, args, device)
        model.cfg_scale = float(args.cfg_scale)
        rows = []
        for order, clip_item in enumerate(clips):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = staircase_rollout(
                    model, clip_item["z"], clip_item["cond"], total_len=generated, noise=clip_item["noise"], **roll,
                ).latents
            frames = decode_latents_01(vae, pred[:, :, :total])
            real = clip_item["real_u8"].to(frames.device)[clip_item["index"].to(frames.device)].float() / 255.0
            length = min(frames.shape[0], real.shape[0])
            pred_clip, _ = embed_strided(clip, frames, int(args.embed_stride))
            row = {
                "episode": clip_item["episode"],
                "task": clip_item["task"],
                "length": clip_item["length"],
                "n_reversals": clip_item["n_reversals"],
                "vae_psnr": clip_item["vae_psnr"],
                "psnr": (-10 * torch.log10((frames[:length] - real[:length]).pow(2).mean((1, 2, 3)).clamp_min(1e-10))).cpu(),
                "clip_pred": pred_clip,
                "clip_gt": clip_item["clip_gt"],
                "clip_ref": clip_item["clip_ref"],
                "lap": laplacian_energy(frames).cpu(),
                "lap_gt": clip_item["lap_gt"],
                "luma": (frames * luma_w).sum(1).mean((1, 2)).cpu(),
                "luma_gt": clip_item["luma_gt"],
                "block": block_change(frames),
                "block_gt": clip_item["block_gt"],
            }
            if i3d is not None:
                row["i3d"] = i3d_window_features(i3d, frames)
                row["i3d_gt"] = clip_item["i3d_gt"]
            if order < int(args.save_videos):
                both = torch.cat([frames[:length].cpu(), real[:length].cpu()], dim=3)
                write_video(
                    out_dir / f"{name}_ep{clip_item['episode']:06d}.mp4",
                    (both.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1),
                    fps=15,
                )
            rows.append(row)
            del frames, real, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del model
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, rows)
        else:
            gathered = [rows]
        if rank == 0:
            flat = sorted((item for part in gathered for item in part), key=lambda item: item["episode"])
            torch.save(flat, out_dir / f"{name}_rows.pt")
            results[name] = summarise_droid(flat, bins, stride=int(args.embed_stride))
            print0(format_summary(name, results[name], DROID_COLUMNS))
            (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
