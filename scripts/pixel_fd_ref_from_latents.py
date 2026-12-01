"""Fit a pixel-space reference Gaussian from cached real latents."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from miniworld.posttrain.fd_loss import build_extractor
from miniworld.posttrain.fd_roll import decode_for_features
from miniworld.vae.codec import load_wan22_vae


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latents", required=True, help="Path to cache_real_latents.py .pt")
    ap.add_argument("--vae_checkpoint", required=True)
    ap.add_argument("--space", default="dinov2_b14")
    ap.add_argument("--weights", required=True, help="Local backbone checkpoint")
    ap.add_argument("--output", required=True, help="Output .npz path")
    ap.add_argument("--decode_chunks", type=int, default=3)
    ap.add_argument("--chunk_size", type=int, default=2)
    ap.add_argument("--frame_stride", type=int, default=2)
    ap.add_argument("--centred", action="store_true", help="Subtract each clip's own frame mean")
    ap.add_argument(
        "--all_windows",
        action="store_true",
        help="Score every non-overlapping window of each clip instead of one random window",
    )
    args = ap.parse_args()

    device = torch.device("cuda")
    clips = torch.load(args.latents, map_location="cpu")["latents"]
    vae = load_wan22_vae(SimpleNamespace(vae_checkpoint=args.vae_checkpoint))
    extractor, dim, mean, std, hw = build_extractor(args.space, device, weights=args.weights)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    span = (int(args.decode_chunks) + 1) * int(args.chunk_size)
    sums = torch.zeros(dim, dtype=torch.float64, device=device)
    outer = torch.zeros(dim, dim, dtype=torch.float64, device=device)
    total = 0

    for k, clip in enumerate(clips, 1):
        if args.all_windows:
            starts = range(0, clip.shape[1] - span + 1, span)
        else:
            starts = [int(torch.randint(0, clip.shape[1] - span + 1, (1,)).item())]
        for start in starts:
            tail = clip[:, start : start + span].unsqueeze(0).to(device, dtype=torch.float32)
            frames = decode_for_features(
                vae, tail, int(args.chunk_size), int(args.frame_stride), checkpoint=False
            )
            x = torch.nn.functional.interpolate(frames, size=hw, mode="bilinear", antialias=True)
            feats = extractor(((x - mean_t) / std_t).float()).double()
            if args.centred:
                feats = feats - feats.mean(0, keepdim=True)
            sums += feats.sum(0)
            outer += feats.T @ feats
            total += feats.shape[0]
        if k % 64 == 0 or k == len(clips):
            print(f"[PixelRef] {k}/{len(clips)} clips ({total} frames)", flush=True)

    mu = sums / total
    sigma = (outer - total * mu.unsqueeze(1) * mu.unsqueeze(0)) / (total - 1)
    rank = int(torch.linalg.matrix_rank(sigma).item())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        mu=mu.cpu().numpy(),
        sigma=sigma.cpu().numpy(),
        space=np.array(args.space),
        weights=np.array(str(Path(args.weights).resolve())),
        frames=np.array(total),
        clips=np.array(int(clips.shape[0])),
        dim=np.array(dim),
        centred=np.array(bool(args.centred)),
    )
    print(
        f"[PixelRef] space={args.space} centred={args.centred} clips={len(clips)} "
        f"frames={total} dim={dim} rank={rank} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
