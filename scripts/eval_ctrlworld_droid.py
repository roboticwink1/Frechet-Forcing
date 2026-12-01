#!/usr/bin/env python3
"""DROID reversal-replay evaluation of Ctrl-World rollouts (``ctrlworld_ff/gen_droid.py``).

The metrics of ``eval_paper_droid.py`` on Ctrl-World's 5 Hz, three-camera output: per view, PSNR
against the replayed real frames; CLIP-FD of every 3rd generated frame (~0.6 s, the paper's every
8th at 15 Hz) against the SVD-VAE reconstructions of all frames of the evaluated episodes
(``real_clip_fd`` is the same for the replayed reconstructions); FVD on non-overlapping 16-frame
I3D windows against the replayed reconstructions; sharpness (Laplacian energy) and brightness
ratios to them. Bins are the paper's 15 Hz frame bins divided by 3 (0-17 s, ..., 200-267 s).
Summaries are written for all views, the two exterior cameras and the wrist camera.

Usage: CUDA_VISIBLE_DEVICES=0 python scripts/eval_ctrlworld_droid.py --videos base=<dir> [ff=<dir> ...] --out_dir <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ctrlworld_ff import VIEW_HW, VIEWS
from ctrlworld_ff.rollout import CtrlWorldPaths, droid_episode
from miniworld.eval.fvd import DEFAULT_I3D_PATH, load_i3d
from miniworld.eval.paper import embed_strided, frechet_between, i3d_window_features, laplacian_energy
from miniworld.posttrain.fd_loss import build_local_vit

BINS = (1, 84, 170, 340, 596, 999, 1334)  # 5 Hz frames; the paper's 1, 253, 509, 1021, 1789, 2997, 4001 / 3
GROUPS = {"all": (0, 1, 2), "exterior": (0, 1), "wrist": (2,)}
LUMA = (0.299, 0.587, 0.114)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="+", required=True, help="name=dir pairs of gen_droid.py outputs")
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--episodes", default="assets/droid_episodes_32.json")
    p.add_argument("--clip_checkpoint", default="weights/vit_base_patch16_clip_224.openai.pth")
    p.add_argument("--i3d", default=DEFAULT_I3D_PATH)
    p.add_argument("--embed_stride", type=int, default=3)
    p.add_argument("--bins", default=",".join(map(str, BINS)), help="5 Hz frame edges (shorter rollouts: fewer edges)")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def read_video(path: Path) -> torch.Tensor:
    from decord import VideoReader, cpu

    vr = VideoReader(str(path), ctx=cpu(0))
    return torch.from_numpy(vr.get_batch(range(len(vr))).asnumpy()).permute(0, 3, 1, 2).float() / 255


def split_views(frames: torch.Tensor):
    h = VIEW_HW[0]
    return [frames[:, :, v * h : (v + 1) * h] for v in range(len(VIEWS))]


@torch.no_grad()
def reconstruct(vae, frames01: torch.Tensor, chunk: int = 7) -> torch.Tensor:
    """SVD-VAE reconstruction of (T, 3, H, W) frames in [0, 1]."""
    out = []
    for i in range(0, len(frames01), chunk):
        x = frames01[i : i + chunk].to(vae.device, vae.dtype) * 2 - 1
        z = vae.encode(x).latent_dist.mode()
        out.append(((vae.decode(z, num_frames=len(z)).sample.float() + 1) * 0.5).clamp(0, 1).cpu())
    return torch.cat(out)


def luma(frames01: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(LUMA).view(1, 3, 1, 1)
    return (frames01.cpu() * w).sum(1).mean((1, 2))


def summarise(rows, views, stride: int, bins=BINS):
    rows = [r for r in rows if r["view"] in views]
    reference = torch.cat([r["clip_ref"] for r in rows])
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = {"frames_5hz": f"{lo}-{hi}", "seconds": f"{lo / 5:.0f}-{hi / 5:.0f}"}
        b["psnr"] = float(torch.cat([r["psnr"][lo:hi] for r in rows]).mean())
        sel = lambda feats: feats[(torch.arange(len(feats)) * stride >= lo) & (torch.arange(len(feats)) * stride < hi)]
        b["clip_fd"] = frechet_between(torch.cat([sel(r["clip_pred"]) for r in rows]), reference)
        b["real_clip_fd"] = frechet_between(torch.cat([sel(r["clip_gt"]) for r in rows]), reference)
        w_lo, w_hi = lo // 16, max(lo // 16 + 1, hi // 16)
        b["fvd"] = frechet_between(torch.cat([r["i3d"][w_lo:w_hi] for r in rows]), torch.cat([r["i3d_gt"][w_lo:w_hi] for r in rows]))
        b["sharp"] = float(torch.cat([r["lap"][lo:hi] for r in rows]).mean() / torch.cat([r["lap_gt"][lo:hi] for r in rows]).mean())
        b["luma"] = float(torch.cat([r["luma"][lo:hi] for r in rows]).mean() / torch.cat([r["luma_gt"][lo:hi] for r in rows]).mean())
        out[f"F{lo:04d}-{hi:04d}"] = b
    out["meta"] = {"clips": len({r["episode"] for r in rows}), "views": list(views)}
    return out


def table(name: str, group: str, summary) -> str:
    cols = ("psnr", "clip_fd", "real_clip_fd", "fvd", "sharp", "luma")
    lines = [f"=== {name} [{group}] episodes={summary['meta']['clips']}", "seconds    " + "".join(f"{c:>14}" for c in cols)]
    for key, b in summary.items():
        if key != "meta":
            lines.append(f"{b['seconds']:>10} " + "".join(f"{b[c]:14.3f}" for c in cols))
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    from diffusers.models import AutoencoderKLTemporalDecoder

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = json.loads(Path(args.episodes).read_text())
    vae = AutoencoderKLTemporalDecoder.from_pretrained(CtrlWorldPaths(ckpt="").svd, subfolder="vae").to(device, torch.bfloat16).eval()
    clip_net = build_local_vit("clip_b16", args.clip_checkpoint, device)
    clip = (clip_net[0], clip_net[2], clip_net[3], clip_net[4])
    i3d = load_i3d(args.i3d, device)
    specs = [s.split("=", 1) for s in args.videos]

    # real side, shared by all models: replayed frames, their reconstructions, and the reference
    real = {}
    for meta in episodes:
        ep = int(meta["episode"])
        src = next((Path(d) / f"ep{ep:06d}.json" for _, d in specs if (Path(d) / f"ep{ep:06d}.json").exists()), None)
        if src is None:
            continue
        index = torch.tensor(json.loads(src.read_text())["source_frame"])
        data = droid_episode(args.data_root, ep)
        views = []
        for v in range(len(VIEWS)):
            raw = ((data["videos"][v] + 1) * 0.5).clamp(0, 1)
            recon = reconstruct(vae, raw)
            gt = recon[index]
            views.append({
                "raw_u8": (raw * 255).round().to(torch.uint8), "index": index, "clip_gt": embed_strided(clip, gt, args.embed_stride)[0].cpu(),
                "clip_ref": embed_strided(clip, recon, 1)[0].cpu(), "i3d_gt": i3d_window_features(i3d, gt),
                "lap_gt": laplacian_energy(gt.to(device)).cpu(), "luma_gt": luma(gt),
            })
        real[ep] = views
        print(f"[eval-ctrlworld] real episode {ep} ({len(index)} frames)", flush=True)

    results, report = {}, []
    for name, d in specs:
        rows = []
        for ep, views in real.items():
            path = Path(d) / f"ep{ep:06d}.mp4"
            if not path.exists():
                print(f"[eval-ctrlworld] {name}: missing {path}", flush=True)
                continue
            gen = split_views(read_video(path))
            for v, (frames, gt) in enumerate(zip(gen, views)):
                raw = gt["raw_u8"][gt["index"]].float() / 255  # stored once per episode, replayed here
                n = min(len(frames), len(raw))
                rows.append({
                    "episode": ep, "view": v,
                    "psnr": -10 * torch.log10((frames[:n] - raw[:n]).pow(2).mean((1, 2, 3)).clamp_min(1e-10)),
                    "clip_pred": embed_strided(clip, frames, args.embed_stride)[0].cpu(), "clip_gt": gt["clip_gt"],
                    "clip_ref": gt["clip_ref"], "i3d": i3d_window_features(i3d, frames), "i3d_gt": gt["i3d_gt"],
                    "lap": laplacian_energy(frames.to(device)).cpu(), "lap_gt": gt["lap_gt"],
                    "luma": luma(frames), "luma_gt": gt["luma_gt"],
                })
        torch.save(rows, out_dir / f"{name}_rows.pt")
        bins = tuple(int(b) for b in args.bins.split(","))
        results[name] = {g: summarise(rows, views, args.embed_stride, bins) for g, views in GROUPS.items()}
        for g in GROUPS:
            report.append(table(name, g, results[name][g]))
            print(report[-1], flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    (out_dir / "summary.txt").write_text("\n\n".join(report) + "\n")


if __name__ == "__main__":
    main()
