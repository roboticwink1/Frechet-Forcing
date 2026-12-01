"""Evaluate a checkpoint against its teacher across multiple rollout horizons."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange

from miniworld.conditioning.actions import ConditioningConfig, build_cond_seq_for_batch
from miniworld.data.droid import build_droid_dataset
from miniworld.data.mix import add_mix_dataset_args, build_configured_pose_dataset
from miniworld.posttrain.common import add_model_args, load_teacher
from miniworld.posttrain.fd_loss import build_local_vit, frechet_distance, psd_sqrt
from miniworld.posttrain.latent_fd import latent_features
from miniworld.posttrain.selfroll import context_drift
from miniworld.posttrain.staircase_rollout import staircase_rollout
from miniworld.sample import write_video
from miniworld.vae.codec import StreamingVAEDecoder, load_wan22_vae, vae_encode


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_args(ap)
    add_mix_dataset_args(ap)
    ap.add_argument("--teacher_checkpoint", required=True)
    ap.add_argument("--student_checkpoint", required=True)
    ap.add_argument("--vae_checkpoint", required=True)
    ap.add_argument("--dataset", choices=["sekai", "re10k", "mix", "droid"], default="sekai")
    ap.add_argument(
        "--episode_from", type=int, default=None,
        help="DROID: evaluate only episodes at or above this index.",
    )
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--pose_dir", default=None)
    ap.add_argument("--clips", type=int, default=32)
    ap.add_argument("--horizons", default="16,32,64,96,120")
    ap.add_argument("--history_len", type=int, default=1)
    ap.add_argument("--ladder_steps", type=int, default=8)
    ap.add_argument("--ladder_ar_step", type=int, default=1)
    ap.add_argument("--stream_inflight_chunks", type=int, default=8)
    ap.add_argument("--stream_max_cache_chunks", type=int, default=24)
    ap.add_argument("--stream_sink_size", type=int, default=1)
    ap.add_argument("--dino_weights", default=os.environ.get("DINO_WEIGHTS_PATH", "weights/dinov2_vitb14_reg4_pretrain.pth"))
    ap.add_argument("--clip_weights", default=os.environ.get("CLIP_WEIGHTS_PATH", "weights/vit_base_patch16_clip_224.openai.pth"))
    ap.add_argument("--dino_ref", default=None)
    ap.add_argument("--clip_ref", default=None)
    ap.add_argument("--latent_ref", default=None)
    ap.add_argument("--vit_stride", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--video_clips", type=int, default=4)
    ap.add_argument("--video_horizon", type=int, default=None)
    return ap.parse_args()


def load_vit(space: str, weights: str, device: torch.device):
    model, _, mean, std, hw = build_local_vit(space, weights, device)
    return model, mean, std, hw


def load_ref(path: str | None) -> tuple | None:
    if not path:
        return None
    blob = np.load(path)
    mu = torch.from_numpy(blob["mu"]).double()
    sigma = torch.from_numpy(blob["sigma"]).double()
    return mu, sigma, psd_sqrt(sigma)


@torch.no_grad()
def vit_embed(net, frames: torch.Tensor, stride: int, batch: int = 64):
    """CLS features of every ``stride``-th frame, and their frame indices."""
    model, mean, std, hw = net
    idx = torch.arange(0, frames.shape[0], stride)
    mean = torch.tensor(mean, device=frames.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=frames.device).view(1, 3, 1, 1)
    out = []
    for s in range(0, len(idx), batch):
        x = frames[idx[s : s + batch]].float()
        x = (F.interpolate(x, size=hw, mode="bilinear", antialias=True) - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cls = model.forward_features(x)[:, 0]
        out.append(cls.float())
    return torch.cat(out).cpu(), idx


def grid_features(z: torch.Tensor, drop_first: int = 2) -> torch.Tensor:
    """Per-latent channel mean and spread over a 2x2 grid, ``(T', 8C)``."""
    x = z[0].float()[:, drop_first:]
    mean = F.adaptive_avg_pool2d(x, 2)
    sq = F.adaptive_avg_pool2d(x * x, 2)
    std = (sq - mean * mean).clamp_min(1e-8).sqrt()
    return torch.cat([mean, std], dim=0).permute(1, 0, 2, 3).reshape(x.shape[1], -1)


def full_fd(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    if a.shape[0] < 2 or b.shape[0] < 2:
        return float("nan")
    ma, mb = a.mean(0), b.mean(0)
    sa = torch.cov(a.T)
    sb = torch.cov(b.T)
    return float(frechet_distance(ma, sa, mb, sb, psd_sqrt(sb)))


def laplacian_energy(frames: torch.Tensor) -> torch.Tensor:
    """Mean squared Laplacian of luma per frame, frames ``(T, 3, H, W)`` in ``[0, 1]``."""
    luma = (0.299 * frames[:, 0] + 0.587 * frames[:, 1] + 0.114 * frames[:, 2]).unsqueeze(1)
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=luma.dtype, device=luma.device).view(1, 1, 3, 3)
    return F.conv2d(luma, k).pow(2).mean(dim=(1, 2, 3))


@torch.no_grad()
def decode_frames(vae, z: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Stream-decode to ``(T, 3, H, W)`` in ``[0, 1]`` on the GPU."""
    dec = StreamingVAEDecoder(vae)
    dec.begin()
    out = []
    try:
        for s in range(0, z.shape[2], chunk):
            rgb = dec.step(z[:1, :, s : s + chunk].float())[0]
            out.append(((rgb.float().clamp(-1, 1) + 1) * 0.5).permute(1, 0, 2, 3))
    finally:
        dec.end()
    return torch.cat(out)


def frame_stats(pred: torch.Tensor, real: torch.Tensor, recon: torch.Tensor) -> Dict[str, torch.Tensor]:
    """PSNR against real frames; appearance statistics against VAE reconstruction."""
    n = min(pred.shape[0], real.shape[0], recon.shape[0])
    pred, real, recon = pred[:n], real[:n], recon[:n]
    mse = (pred - real).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return {
        "psnr": 10 * torch.log10(1.0 / mse),
        "mean_pred": pred.mean(dim=(2, 3)),
        "mean_real": recon.mean(dim=(2, 3)),
        "std_pred": pred.std(dim=(2, 3)).mean(1),
        "std_real": recon.std(dim=(2, 3)).mean(1),
        "lap_pred": laplacian_energy(pred),
        "lap_real": laplacian_energy(recon),
    }


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local}")

    horizons = sorted(int(h) for h in args.horizons.split(","))
    max_h = max(horizons)
    num_raw_frames = 4 * (max_h - 1) + 1
    if args.dataset == "droid":
        dataset = build_droid_dataset(
            args, num_frames=num_raw_frames, randomize=False, color_aug=False
        )
        args.use_action_cond = True
        args.use_pose_cond = False
        args.cond_dim = 4 * int(dataset.d_action)
        args.cond_per_token = False
    else:
        args.use_action_cond = False
        args.use_pose_cond = True
        args.cond_dim = 4 * 6 * 2 * int(args.pose_enc_freq)
        args.cond_per_token = True
        dataset = build_configured_pose_dataset(
            args, num_frames=num_raw_frames, randomize=False, color_aug=False
        )
    vae = load_wan22_vae(args)
    teacher, _ = load_teacher(args.teacher_checkpoint, args, device)
    student, _ = load_teacher(args.student_checkpoint, args, device)
    dino = load_vit("dinov2_b14", args.dino_weights, device) if os.path.exists(args.dino_weights) else None
    clip = load_vit("clip_b16", args.clip_weights, device) if os.path.exists(args.clip_weights) else None
    refs = {
        "dino": load_ref(args.dino_ref),
        "clip": load_ref(args.clip_ref),
        "lat": load_ref(args.latent_ref),
    }
    chunk = int(teacher.df_chunk_size)

    gen = torch.Generator().manual_seed(args.seed)
    all_indices = torch.randperm(len(dataset), generator=gen)[: int(args.clips)].tolist()
    my_slots = list(range(rank, len(all_indices), world))
    vid_h = int(args.video_horizon or max_h)
    vid_dir = Path(args.video_dir) if args.video_dir else None
    if vid_dir is not None and rank == 0:
        vid_dir.mkdir(parents=True, exist_ok=True)

    drift_keys = ("ctx_gap", "ctx_gap_tail", "ctx_std_ratio", "ctx_hf_ratio", "ctx_hf_ratio_tail")
    drift_rows = {name: {h: [] for h in horizons} for name in ("teacher", "student")}
    fstats = {name: [] for name in ("teacher", "student")}
    feats = {
        k: []
        for k in (
            "dino_real", "dino_teacher", "dino_student",
            "clip_real", "clip_teacher", "clip_student",
            "grid_real", "grid_teacher", "grid_student",
            "lat_real", "lat_teacher", "lat_student",
        )
    }
    feat_idx = None
    cond_sens = {"teacher": [], "student": []}
    alt_cond = None

    for slot in my_slots:
        idx = all_indices[slot]
        item = dataset[idx]
        videos = item["videos"].unsqueeze(0).to(device)
        poses = item["poses"].unsqueeze(0).to(device) if "poses" in item else None
        actions = item["actions"].unsqueeze(0).to(device) if "actions" in item else None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latents = vae_encode(vae, rearrange(videos, "b t h w c -> b c t h w").contiguous())
            latents = latents[:, :, :max_h]
            _, _, _, h_lat, w_lat = latents.shape
            cond_seq = build_cond_seq_for_batch(
                cfg=ConditioningConfig(args.use_pose_cond, args.use_action_cond, args.pose_enc_freq),
                poses=poses,
                actions=actions,
                t_latent=latents.shape[2],
                h_lat=h_lat,
                w_lat=w_lat,
            )

        g = torch.Generator(device="cpu").manual_seed(args.seed + slot)
        noise = torch.randn(latents.shape, generator=g).to(device, latents.dtype)
        real_01 = ((videos[0].float().clamp(-1, 1) + 1) * 0.5).permute(0, 3, 1, 2)
        recon_01 = decode_frames(vae, latents)
        if dino is not None:
            fd_real, feat_idx = vit_embed(dino, recon_01, args.vit_stride)
            feats["dino_real"].append(fd_real)
        if clip is not None:
            fc_real, _ = vit_embed(clip, recon_01, args.vit_stride)
            feats["clip_real"].append(fc_real)
        feats["grid_real"].append(grid_features(latents).cpu())
        feats["lat_real"].append(latent_features(latents.float()).cpu())

        decoded_pair = {}
        for name, model in (("teacher", teacher), ("student", student)):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = staircase_rollout(
                    model,
                    latents,
                    cond_seq,
                    total_len=max_h,
                    history_len=int(args.history_len),
                    num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size),
                    grad_outer_steps=0,
                    noise=noise,
                ).latents
            for h in horizons:
                d = context_drift(out[:, :, :h], latents[:, :, :h], chunk)
                drift_rows[name][h].append([d[k] for k in drift_keys])
            pred_01 = decode_frames(vae, out)
            fstats[name].append({k: v.cpu() for k, v in frame_stats(pred_01, real_01, recon_01).items()})
            if dino is not None:
                fd_pred, _ = vit_embed(dino, pred_01, args.vit_stride)
                feats[f"dino_{name}"].append(fd_pred)
            if clip is not None:
                fc_pred, _ = vit_embed(clip, pred_01, args.vit_stride)
                feats[f"clip_{name}"].append(fc_pred)
            feats[f"grid_{name}"].append(grid_features(out).cpu())
            feats[f"lat_{name}"].append(latent_features(out.float()).cpu())
            if vid_dir is not None and slot < int(args.video_clips):
                decoded_pair[name] = pred_01

            cs_h = min(16, max_h)
            other = alt_cond[:, :cs_h] if alt_cond is not None else cond_seq[:, :cs_h].flip(1)
            g2 = torch.Generator(device="cpu").manual_seed(args.seed + 10_000 + slot)
            noise2 = torch.randn(latents[:, :, :cs_h].shape, generator=g2).to(device, latents.dtype)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                by_pose = staircase_rollout(
                    model, latents, other, total_len=cs_h,
                    history_len=int(args.history_len), num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size), grad_outer_steps=0,
                    noise=noise[:, :, :cs_h],
                ).latents
                by_noise = staircase_rollout(
                    model, latents, cond_seq[:, :cs_h], total_len=cs_h,
                    history_len=int(args.history_len), num_steps=int(args.ladder_steps),
                    ar_step=int(args.ladder_ar_step),
                    inflight_chunks=int(args.stream_inflight_chunks),
                    max_cache_chunks=int(args.stream_max_cache_chunks),
                    sink_frames=int(args.stream_sink_size), grad_outer_steps=0,
                    noise=noise2,
                ).latents
            base_cs = out[:, :, :cs_h]
            dp = float((base_cs - by_pose).abs().mean())
            dn = float((base_cs - by_noise).abs().mean())
            cond_sens[name].append([dp / max(dn, 1e-8), dp, dn])

        if alt_cond is None:
            alt_cond = cond_seq.clone()

        if decoded_pair:
            n_vid = min(4 * (vid_h - 1) + 1, real_01.shape[0], decoded_pair["teacher"].shape[0])
            panel = torch.cat(
                [real_01[:n_vid], decoded_pair["teacher"][:n_vid], decoded_pair["student"][:n_vid]],
                dim=3,
            )
            frames_u8 = (panel.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            write_video(vid_dir / f"clip{slot:02d}_gt_teacher_student_{vid_h}lat.mp4", frames_u8, fps=16)

        print(f"[rank {rank}] done clip {slot + 1}/{len(all_indices)} (idx={idx})", flush=True)

    payload = {
        "drift": drift_rows,
        "fstats": fstats,
        "feats": feats,
        "feat_idx": feat_idx,
        "cond_sens": cond_sens,
    }
    gathered = [None] * world if world > 1 else [payload]
    if world > 1:
        dist.all_gather_object(gathered, payload)
    if rank != 0:
        dist.destroy_process_group()
        return

    for p in gathered[1:]:
        for name in ("teacher", "student"):
            for h in horizons:
                drift_rows[name][h].extend(p["drift"][name][h])
            fstats[name].extend(p["fstats"][name])
            cond_sens[name].extend(p["cond_sens"][name])
        for k in feats:
            feats[k].extend(p["feats"][k])
        if feat_idx is None and p["feat_idx"] is not None:
            feat_idx = p["feat_idx"]

    summary: Dict[str, Dict] = {"horizons": {}}
    tail_frames = 4 * chunk

    for h in horizons:
        end_f = 4 * (h - 1) + 1
        tail_s = max(1, end_f - tail_frames)
        vit_mask = (feat_idx < end_f) if feat_idx is not None else None
        vit_tail = ((feat_idx >= max(0, end_f - 4 * 8)) & (feat_idx < end_f)) if feat_idx is not None else None

        def cat_vit(key: str, mask) -> torch.Tensor:
            return torch.cat([f[mask[: f.shape[0]]] for f in feats[key]], dim=0)

        def cat_lat(key: str, s: int, e: int) -> torch.Tensor:
            return torch.cat([f[max(0, s - 2) : max(0, e - 2)] for f in feats[key]], dim=0)

        def fd_to_ref(x: torch.Tensor, ref) -> float:
            x = x.double()
            if ref is None or x.shape[0] < 2:
                return float("nan")
            mu_r, sig_r, sqrt_r = ref
            return float(frechet_distance(x.mean(0), torch.cov(x.T), mu_r, sig_r, sqrt_r))

        row: Dict[str, Dict[str, float]] = {}
        for name in ("teacher", "student"):
            d_arr = torch.tensor(drift_rows[name][h]).mean(0).tolist()
            d = dict(zip(drift_keys, d_arr))

            psnr_all = torch.stack([s["psnr"][1:end_f].mean() for s in fstats[name]]).mean().item()
            psnr_tail = torch.stack([s["psnr"][tail_s:end_f].mean() for s in fstats[name]]).mean().item()

            mp = torch.stack([s["mean_pred"][tail_s:end_f].mean(0) for s in fstats[name]])
            mr = torch.stack([s["mean_real"][tail_s:end_f].mean(0) for s in fstats[name]])
            rgb_bias = (mp - mr).mean(0).abs().max().item()
            rgb_err = (mp - mr).abs().mean().item()

            sp = torch.stack([s["std_pred"][tail_s:end_f].mean() for s in fstats[name]])
            sr = torch.stack([s["std_real"][tail_s:end_f].mean() for s in fstats[name]])
            rgb_std_ratio = (sp / sr.clamp_min(1e-6)).mean().item()

            lp = torch.stack([s["lap_pred"][tail_s:end_f].mean() for s in fstats[name]])
            lr = torch.stack([s["lap_real"][tail_s:end_f].mean() for s in fstats[name]])
            lap_ratio = (lp.sqrt() / lr.clamp_min(1e-12).sqrt()).mean().item()

            d_fd = full_fd(cat_vit(f"dino_{name}", vit_mask), cat_vit("dino_real", vit_mask)) if dino else float("nan")
            d_fd_tail = full_fd(cat_vit(f"dino_{name}", vit_tail), cat_vit("dino_real", vit_tail)) if dino else float("nan")
            c_fd = full_fd(cat_vit(f"clip_{name}", vit_mask), cat_vit("clip_real", vit_mask)) if clip else float("nan")
            c_fd_tail = full_fd(cat_vit(f"clip_{name}", vit_tail), cat_vit("clip_real", vit_tail)) if clip else float("nan")
            g_fd = full_fd(cat_lat(f"grid_{name}", 2, h), cat_lat("grid_real", 2, h))
            g_fd_tail = full_fd(cat_lat(f"grid_{name}", max(2, h - 8), h), cat_lat("grid_real", max(2, h - 8), h))
            l_fd = full_fd(cat_lat(f"lat_{name}", 2, h - 1), cat_lat("lat_real", 2, h - 1))
            l_fd_tail = full_fd(cat_lat(f"lat_{name}", max(2, h - 9), h - 1), cat_lat("lat_real", max(2, h - 9), h - 1))
            d_ref = fd_to_ref(cat_vit(f"dino_{name}", vit_tail), refs["dino"]) if dino else float("nan")
            c_ref = fd_to_ref(cat_vit(f"clip_{name}", vit_tail), refs["clip"]) if clip else float("nan")
            l_ref = fd_to_ref(cat_lat(f"lat_{name}", 2, h - 1), refs["lat"])
            l_ref_tail = fd_to_ref(cat_lat(f"lat_{name}", max(2, h - 9), h - 1), refs["lat"])

            row[name] = {
                **d,
                "psnr": psnr_all,
                "psnr_tail": psnr_tail,
                "rgb_bias_tail": rgb_bias,
                "rgb_err_tail": rgb_err,
                "rgb_std_ratio_tail": rgb_std_ratio,
                "lap_ratio_tail": lap_ratio,
                "dino_fd": d_fd,
                "dino_fd_tail": d_fd_tail,
                "clip_fd": c_fd,
                "clip_fd_tail": c_fd_tail,
                "grid_fd": g_fd,
                "grid_fd_tail": g_fd_tail,
                "lat_fd": l_fd,
                "lat_fd_tail": l_fd_tail,
                "dino_fdref_tail": d_ref,
                "clip_fdref_tail": c_ref,
                "lat_fdref": l_ref,
                "lat_fdref_tail": l_ref_tail,
            }
        summary["horizons"][h] = row

    summary["cond_sensitivity"] = {
        name: dict(
            zip(
                ("ratio", "from_pose", "from_noise"),
                torch.tensor(cond_sens[name]).mean(0).tolist(),
            )
        )
        for name in ("teacher", "student")
    }

    cols = [
        ("ctx_gap", "gap", "{:6.3f}"),
        ("ctx_hf_ratio_tail", "hf_t", "{:5.3f}"),
        ("psnr_tail", "psnr_t", "{:6.2f}"),
        ("lap_ratio_tail", "lap_t", "{:5.3f}"),
        ("rgb_std_ratio_tail", "std_t", "{:5.3f}"),
        ("rgb_bias_tail", "bias", "{:5.3f}"),
        ("dino_fd_tail", "dino_t", "{:6.1f}"),
        ("clip_fd_tail", "clip_t", "{:6.1f}"),
        ("grid_fd_tail", "grid_t", "{:6.1f}"),
        ("lat_fd_tail", "lat_t", "{:6.1f}"),
    ]
    if any(refs.values()):
        cols += [
            ("dino_fdref_tail", "d_ref", "{:6.1f}"),
            ("clip_fdref_tail", "c_ref", "{:6.1f}"),
            ("lat_fdref", "l_ref", "{:6.1f}"),
        ]
    hdr = f"{'H':>4} {'who':>8} " + " ".join(f"{short:>7}" for _, short, _ in cols)
    print("\n" + hdr)
    print("-" * len(hdr))
    for h in horizons:
        for name in ("teacher", "student"):
            r = summary["horizons"][h][name]
            vals = " ".join(fmt.format(r[k]).rjust(7) for k, _, fmt in cols)
            print(f"{h:>4} {name:>8} {vals}")
        print("-" * len(hdr))
    cs = summary["cond_sensitivity"]
    print(
        f"cond_sensitivity (16 latents): "
        f"teacher={cs['teacher']['ratio']:.3f} (pose={cs['teacher']['from_pose']:.4f}, noise={cs['teacher']['from_noise']:.4f})  "
        f"student={cs['student']['ratio']:.3f} (pose={cs['student']['from_pose']:.4f}, noise={cs['student']['from_noise']:.4f})"
    )

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out_json}")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
