"""Horizon-binned metrics for DROID replay rollouts (Tables 1 and 2).

Reads ``<run_dir>/latents/ep*.pt`` written by ``droid_replay_rollout.py`` and the shared
ground truth in ``--gt_dir``, and writes ``<run_dir>/metrics.json``. Per-episode statistics
are cached in ``<run_dir>/metrics_cache/`` so that adding rollouts only costs the new ones.

The ground truth is the VAE reconstruction of the real episode, replayed with the same
forward-backward frame index. Following the paper, CLIP-FD embeds every eighth generated
frame and compares it against all reconstructed frames of the evaluated GT episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from miniworld.eval.droid_replay import load_episode_list, stream_decode_uint8
from miniworld.eval.fvd import load_i3d
from miniworld.eval.horizon import DEFAULT_BINS, aggregate, rollout_stats, vit_features
from miniworld.posttrain.fd_loss import build_local_vit
from miniworld.vae.codec import load_wan22_vae

MAX_FRAMES = DEFAULT_BINS[-1][1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--gt_dir", default="outputs/cvpr27/droid_replay/gt")
    p.add_argument("--episodes", default="assets/eval_splits/droid_replay_32.json")
    p.add_argument("--vae_checkpoint", default="checkpoints/Wan2.2_VAE.pth")
    p.add_argument("--clip_weights", default="weights/vit_base_patch16_clip_224.openai.pth")
    p.add_argument("--i3d_weights", default="weights/i3d_torchscript.pt")
    return p.parse_args()


def save_stats(path: Path, stats) -> None:
    flat = {f"{b}/{k}": v for b, d in stats.items() for k, v in d.items()}
    np.savez(path, **flat)


def load_stats(path: Path):
    blob = np.load(path)
    out = {}
    for key in blob.files:
        b, k = key.split("/", 1)
        out.setdefault(b, {})[k] = blob[key]
    return out


def gt_frames(vae, gt_dir: Path, ep: int):
    rec = torch.load(gt_dir / f"ep{ep:06d}.pt")
    recon = stream_decode_uint8(vae, rec["latents"].cuda())
    index = rec["index"].numpy()
    index = np.clip(index, 0, len(recon) - 1)
    return recon, recon[index[:MAX_FRAMES]]


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    run, gt_dir = Path(args.run_dir), Path(args.gt_dir)
    cache = run / "metrics_cache"
    cache.mkdir(parents=True, exist_ok=True)
    episodes = [ep for ep in load_episode_list(args.episodes) if (run / "latents" / f"ep{ep:06d}.pt").exists()]

    vae = load_wan22_vae(args)
    model, dim, mean, std, hw = build_local_vit("clip_b16", args.clip_weights, device)
    assert dim == 768, f"expected 768-d pre-projection CLIP CLS features, got {dim}"
    clip = (model, mean, std, hw)
    i3d = load_i3d(args.i3d_weights, device)

    ref_path = gt_dir / "clip_ref_features.npz"
    ref_feats = dict(np.load(ref_path)) if ref_path.exists() else {}

    per_rollout = []
    for ep in episodes:
        cpath = cache / f"ep{ep:06d}.npz"
        need_ref = f"ep{ep:06d}" not in ref_feats
        if cpath.exists() and not need_ref:
            per_rollout.append(load_stats(cpath))
            continue
        recon, gt = gt_frames(vae, gt_dir, ep)
        if need_ref:
            ref_feats[f"ep{ep:06d}"] = vit_features(model, mean, std, hw, recon, device)
            np.savez(ref_path, **ref_feats)
        if cpath.exists():
            per_rollout.append(load_stats(cpath))
            continue
        pred = stream_decode_uint8(vae, torch.load(run / "latents" / f"ep{ep:06d}.pt").cuda())[:MAX_FRAMES]
        stats = rollout_stats(pred, gt, clip=clip, i3d=i3d, device=device)
        save_stats(cpath, stats)
        per_rollout.append(stats)
        print(f"[metrics] {run.name} ep={ep} done", flush=True)

    clip_ref = np.concatenate([ref_feats[f"ep{ep:06d}"] for ep in episodes], 0)
    table = aggregate(per_rollout, clip_ref)
    report = {"run": str(run), "episodes": episodes, "num_ref_frames": int(clip_ref.shape[0]), "bins": table}
    (run / "metrics.json").write_text(json.dumps(report, indent=2))
    for name, row in table.items():
        print(
            f"{name:>10}  CLIP-FD {row['clip_fd']:7.1f} (GT {row['clip_fd_gt']:5.1f})  FVD {row['fvd']:7.1f}  "
            f"bright {row['brightness']:.2f}  flicker {row['flicker']:.2f} (GT {row['flicker_gt']:.2f})  "
            f"PSNR {row['psnr']:.1f}  n={row['num_rollouts']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
