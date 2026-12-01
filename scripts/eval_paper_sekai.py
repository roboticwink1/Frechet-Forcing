#!/usr/bin/env python3
"""Sekai long-horizon evaluation: holdout CLIP-FD, brightness, flicker, counterfactual turns.

Clips roll out from one real context latent along their recorded camera trajectory
(448 latents, 1789 frames) and then along other held-out clips' relative motion,
to 1001 latents (4001 frames). CLIP-FD uses a Gaussian fit on reconstructed
training frames (``--clip_ref``). The GT row is that same distance on the
recorded frames of each bin.

Turn forks leave the shared prefix at frame 893 (latent 224) and frame 3581
(latent 896), one left and one right. The commanded left-right gap is 70.5
degrees. ``turn_acc`` is the fraction of clips whose estimated yaw orders the
two branches the commanded way; the paper reports 97% at frame 3581. Camera
yaw comes from VGGT when ``--vggt_checkpoint`` is set.

``--videos name=dir`` scores rollouts of another model saved by its own sampler instead of a
MiniWorld checkpoint (``lingbot_ff/gen_paper_sekai.py``: ``clip{index:04d}.mp4`` with the 4001
frames, ``clip{index:04d}_t{prefix}{L,R}.mp4`` with each turn branch from its origin frame).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.conditioning.poses import chain_poses
from miniworld.data.sekai import build_pose_video_dataset
from miniworld.eval.fvd import DEFAULT_I3D_PATH, load_i3d
from miniworld.eval.paper import (
    EMBED_STRIDE,
    PAPER_BIN_SPEC,
    SEKAI_COLUMNS,
    SEKAI_GT_LATENTS,
    SEKAI_LATENTS,
    TURN_DEG_PER_FRAME,
    TURN_LATENTS,
    TURN_PREFIXES,
    block_change,
    commanded,
    decode_latents_01,
    embed_strided,
    format_summary,
    frame_of_latent,
    i3d_window_features,
    laplacian_energy,
    luma_series,
    parse_latent_bins,
    rel_motion,
    rgb_len,
    summarise_sekai,
    turn_poses,
)
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.posttrain.fd_loss import build_local_vit
from miniworld.posttrain.staircase_rollout import staircase_rollout
from miniworld.sample import write_video
from miniworld.vae.codec import load_wan22_vae, print0, vae_encode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--checkpoints", nargs="*", default=[], help="name=path pairs")
    parser.add_argument("--videos", nargs="*", default=[], help="name=dir pairs of saved rollouts")
    parser.add_argument("--vae_checkpoint", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pose_dir", required=True)
    parser.add_argument("--filter_cache_dir", default=None)
    parser.add_argument("--clip_checkpoint", required=True)
    parser.add_argument("--clip_ref", required=True, help="training-frame CLIP Gaussian (.npz with mu, sigma)")
    parser.add_argument("--i3d", default=DEFAULT_I3D_PATH)
    parser.add_argument("--vggt_checkpoint", default=None)
    parser.add_argument("--vggt_repo", default="")
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--clip_ids", default="")
    parser.add_argument("--gt_len", type=int, default=SEKAI_GT_LATENTS)
    parser.add_argument("--total_len", type=int, default=SEKAI_LATENTS)
    parser.add_argument("--bins", default=PAPER_BIN_SPEC)
    parser.add_argument("--embed_stride", type=int, default=EMBED_STRIDE)
    parser.add_argument("--follow_span", type=int, default=48)
    parser.add_argument("--follow_every", type=int, default=96)
    parser.add_argument("--turn_prefixes", default=",".join(str(p) for p in TURN_PREFIXES))
    parser.add_argument("--turn_len", type=int, default=TURN_LATENTS)
    parser.add_argument("--turn_deg", type=float, default=TURN_DEG_PER_FRAME)
    parser.add_argument("--save_videos", type=int, default=0)
    parser.add_argument("--only_clips", default="", help="evaluate these clip indices, keeping the chained poses of --clips")
    parser.add_argument("--save_turn_videos", action="store_true", help="also write each turn branch from its fork frame")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


class CameraEstimator:
    """VGGT yaw of the last frame of a window relative to its first frame."""

    def __init__(self, repo: str, checkpoint: str, device: torch.device):
        if repo:
            sys.path.insert(0, repo)
        try:
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        except ImportError:
            from model.vggt.models.vggt import VGGT
            from model.vggt.utils.pose_enc import pose_encoding_to_extri_intri

        state = torch.load(checkpoint, map_location="cpu")
        self.model = VGGT()
        self.model.load_state_dict(state.get("model", state), strict=True)
        self.model = self.model.eval().to(device)
        self.decode = pose_encoding_to_extri_intri
        self.device = device

    @torch.no_grad()
    def windows(self, frames: torch.Tensor, starts, span: int, samples: int = 8):
        measured = []
        for start in starts:
            index = torch.linspace(start, start + span, samples).round().long().clamp_max(frames.shape[0] - 1)
            image = F.interpolate(frames[index].float().to(self.device), size=(392, 518), mode="bilinear", antialias=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                aggregated, _ = self.model.aggregator(image.unsqueeze(0))
            with torch.autocast("cuda", enabled=False):
                # recent VGGT keeps only the layers its heads read and returns None for the rest
                encoded = self.model.camera_head([None if layer is None else layer.float() for layer in aggregated])[-1]
            extrinsics, _ = self.decode(encoded.float(), image.shape[-2:])
            extrinsics = extrinsics[0].double().cpu()
            pad = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=extrinsics.dtype)
            yaw, direction, _ = rel_motion(
                torch.cat([extrinsics[0], pad]), torch.cat([extrinsics[-1], pad]),
            )
            measured.append((yaw, direction))
        return measured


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

    args.use_action_cond = False
    args.use_pose_cond = True
    args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
    args.cond_per_token = True
    gt_latents, total = int(args.gt_len), int(args.total_len)
    n_gt, n_all = rgb_len(gt_latents), rgb_len(total)
    bins = parse_latent_bins(args.bins)
    if bins[-1] > total:
        raise ValueError(f"last bin edge {bins[-1]} is past --total_len {total}")
    prefixes = [int(part) for part in args.turn_prefixes.split(",") if part.strip()]
    prefixes = [prefix for prefix in prefixes if prefix + int(args.turn_len) <= total]

    dataset = build_pose_video_dataset(
        "sekai",
        data_root=args.data_root,
        pose_dir=args.pose_dir,
        num_frames=n_gt,
        frame_interval=1,
        resize_hw=(args.resize_h, args.resize_w),
        randomize=False,
        color_aug=False,
        filter_cache_dir=args.filter_cache_dir,
    )
    if args.clip_ids:
        picks = [int(part) for part in args.clip_ids.split(",") if part.strip()]
    else:
        picks = np.unique(np.round(np.linspace(0, len(dataset) - 1, int(args.clips))).astype(int)).tolist()
    only = {int(part) for part in args.only_clips.split(",") if part.strip()}
    chosen = [order for order, index in enumerate(picks) if not only or index in only]
    mine = [(order, picks[order]) for order in chosen[rank::world]]

    vae = load_wan22_vae(args)
    cond_cfg = ConditioningConfig(True, False, int(args.pose_enc_freq))
    clip_net = build_local_vit("clip_b16", args.clip_checkpoint, device)
    clip = (clip_net[0], clip_net[2], clip_net[3], clip_net[4])
    try:
        i3d = load_i3d(args.i3d, device)
    except FileNotFoundError as exc:
        print0(str(exc))
        i3d = None
    estimator = None
    if args.vggt_checkpoint:
        estimator = CameraEstimator(args.vggt_repo, args.vggt_checkpoint, device)
    elif rank == 0:
        print0("[paper-sekai] no --vggt_checkpoint, skipping yaw correlation and turn accuracy")
    starts = list(range(0, n_all - int(args.follow_span), int(args.follow_every)))
    ref_blob = np.load(args.clip_ref)
    refs = {"clip": (torch.from_numpy(ref_blob["mu"]).double(), torch.from_numpy(ref_blob["sigma"]).double())}

    def cond_of(poses: torch.Tensor, n_lat: int, latents: torch.Tensor) -> torch.Tensor:
        return build_cond_seq_for_batch(
            cfg=cond_cfg,
            poses=poses.unsqueeze(0).to(device),
            actions=None,
            t_latent=n_lat,
            h_lat=latents.shape[3],
            w_lat=latents.shape[4],
        )

    prepared = []
    for order, index in mine:
        sample = dataset[index]
        n_donors = max(0, math.ceil((n_all - n_gt) / max(n_gt - 1, 1)))
        donors = [dataset[picks[(order + k) % len(picks)]]["poses"][:n_gt] for k in range(1, n_donors + 1)]
        video = sample["videos"].unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            latents = vae_encode(vae, rearrange(video, "b t h w c -> b c t h w").contiguous())[:, :, :gt_latents]
        poses = chain_poses(sample["poses"][:n_gt], donors, n_all)
        with torch.no_grad():
            cond = cond_of(poses, total, latents)
        recon = decode_latents_01(vae, latents)
        generator = torch.Generator().manual_seed(int(args.seed) * 100003 + index)
        padded = torch.zeros(1, latents.shape[1], total, latents.shape[3], latents.shape[4], dtype=latents.dtype, device=device)
        padded[:, :, :gt_latents] = latents
        item = {
            "idx": index,
            "z": padded,
            "cond": cond,
            "poses": poses,
            "noise": torch.randn((1, latents.shape[1], total, latents.shape[3], latents.shape[4]), generator=generator).to(device, latents.dtype),
            "real": ((video[0].float() + 1) * 0.5).permute(0, 3, 1, 2).contiguous()[:recon.shape[0]],
            "lap_real": laplacian_energy(recon).cpu(),
            "luma_real": luma_series(recon).cpu(),
            "block_real": block_change(recon),
        }
        item["clip_real"], item["clip_idx"] = embed_strided(clip, recon, int(args.embed_stride))
        if i3d is not None:
            item["i3d_real"] = i3d_window_features(i3d, recon)
        if estimator is not None:
            gt_starts = [start for start in starts if start + int(args.follow_span) < recon.shape[0]]
            item["follow_real"] = estimator.windows(recon, gt_starts, int(args.follow_span))
            item["follow_starts"] = gt_starts
        item["cmd"] = commanded(poses, starts, int(args.follow_span))
        item["turns"] = {}
        for prefix in prefixes:
            for sign, tag in ((1.0, "L"), (-1.0, "R")):
                branch = turn_poses(
                    poses, frame_of_latent(prefix) + 1, 4 * int(args.turn_len), sign * float(args.turn_deg),
                )
                with torch.no_grad():
                    item["turns"][(prefix, tag)] = (cond_of(branch, prefix + int(args.turn_len), latents), branch)
        prepared.append(item)
        del video, recon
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
    def read_frames(path: Path) -> torch.Tensor:
        from decord import VideoReader, cpu

        reader = VideoReader(os.fspath(path), ctx=cpu(0))
        return torch.from_numpy(reader.get_batch(list(range(len(reader)))).asnumpy()).permute(0, 3, 1, 2).to(device).float() / 255.0

    results = {}
    sources = [("ckpt", spec) for spec in args.checkpoints] + [("videos", spec) for spec in args.videos]
    for kind, spec in sources:
        name, path = spec.split("=", 1)
        if kind == "ckpt":
            model, _ = load_teacher(path, args, device)
            model.cfg_scale = float(args.cfg_scale)
        rows = []
        for item in prepared:
            if kind == "videos":
                frames = read_frames(Path(path) / f"clip{item['idx']:04d}.mp4")
                pred = None
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred = staircase_rollout(
                        model, item["z"], item["cond"], total_len=total, noise=item["noise"], **roll,
                    ).latents
                frames = decode_latents_01(vae, pred)
            real = item["real"]
            length = min(frames.shape[0], real.shape[0])
            row = {
                "idx": item["idx"],
                "psnr": (-10 * torch.log10((frames[:length] - real[:length].to(frames.device)).pow(2).mean((1, 2, 3)).clamp_min(1e-10))).cpu(),
                "lap": laplacian_energy(frames).cpu(),
                "luma": luma_series(frames).cpu(),
                "block": block_change(frames),
                "lap_real": item["lap_real"],
                "luma_real": item["luma_real"],
                "block_real": item["block_real"],
                "clip_real": item["clip_real"],
                "clip_idx": item["clip_idx"],
            }
            row["clip_pred"], row["clip_idx_pred"] = embed_strided(clip, frames, int(args.embed_stride))
            if i3d is not None:
                row["i3d"] = i3d_window_features(i3d, frames)
                row["i3d_real"] = item["i3d_real"]
            if estimator is not None:
                row["follow_pred"] = estimator.windows(frames, starts, int(args.follow_span))
                row["follow_real"] = item.get("follow_real", [])
                row["cmd"] = item["cmd"]
                turns = {}
                for prefix in prefixes:
                    for tag in ("L", "R"):
                        branch_cond, branch_poses = item["turns"][(prefix, tag)]
                        origin = frame_of_latent(prefix)
                        if kind == "videos":
                            branch_frames = read_frames(Path(path) / f"clip{item['idx']:04d}_t{prefix}{tag}.mp4")
                            span = branch_frames.shape[0] - 1
                            (yaw, _), = estimator.windows(branch_frames, [0], span)
                        else:
                            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                branch_latents = staircase_rollout(
                                    model, item["z"], branch_cond,
                                    total_len=prefix + int(args.turn_len),
                                    noise=item["noise"],
                                    **roll,
                                ).latents
                            branch_frames = decode_latents_01(vae, branch_latents)
                            span = branch_frames.shape[0] - 1 - origin
                            (yaw, _), = estimator.windows(branch_frames, [origin], span)
                        turns[(prefix, tag)] = (yaw, commanded(branch_poses, [origin], span)[0][0])
                        if args.save_turn_videos and kind == "ckpt":
                            write_video(
                                out_dir / f"{name}_clip{item['idx']:04d}_t{prefix}{tag}.mp4",
                                (branch_frames[origin:].clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu(),
                                fps=16,
                            )
                        del branch_frames
                row["turns"] = turns
            if item["idx"] in picks[:int(args.save_videos)]:
                write_video(
                    out_dir / f"{name}_clip{item['idx']:04d}.mp4",
                    (frames.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu(),
                    fps=16,
                )
            rows.append(row)
            del frames, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if kind == "ckpt":
            del model
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, rows)
        else:
            gathered = [rows]
        if rank == 0:
            flat = sorted((row for part in gathered for row in part), key=lambda row: row["idx"])
            torch.save(flat, out_dir / f"{name}_rows.pt")
            results[name] = summarise_sekai(flat, bins, gt_latents, refs, starts)
            print0(format_summary(name, results[name], SEKAI_COLUMNS))
            (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
