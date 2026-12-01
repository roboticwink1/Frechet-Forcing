"""Fit a reference Gaussian in VAE latent space from cached real latents."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from miniworld.posttrain.latent_fd import SPACE, fit_reference


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latents", required=True, help="Path to a cache_real_latents.py .pt file")
    ap.add_argument("--output", required=True, help="Output .npz path")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--drop_first", type=int, default=2)
    ap.add_argument(
        "--centred",
        action="store_true",
        help="Subtract each clip's own window mean before fitting.",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.latents, map_location="cpu")
    clips = blob["latents"]
    stats = fit_reference(
        clips,
        window=int(args.window),
        stride=int(args.stride),
        drop_first=int(args.drop_first),
        device=device,
        centred=bool(args.centred),
    )
    rank = int(torch.linalg.matrix_rank(torch.from_numpy(stats["sigma"])).item())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **stats)
    print(
        f"[LatentRefStats] space={SPACE} clips={int(stats['clips'])} "
        f"windows={int(stats['windows'])} dim={int(stats['dim'])} rank={rank} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
