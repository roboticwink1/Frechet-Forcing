"""Reference statistics for Fréchet Forcing on Wan2.1 from cached real clips.

* latent (L_ctx): clip-centred moments of 2-latent windows over real segments spanning the
  ``grad_blocks`` gradient-carrying blocks, i.e. exactly what ``train.py`` scores;
* DINOv2 (L_real): marginal moments of VAE reconstructions decoded exactly as in training
  (``decode_latents`` latents after ``decode_warm`` warm-up latents, every ``frame_stride``-th frame).

Outputs use the formats of ``scripts/latent_fd_ref_stats.py`` and
``scripts/pixel_fd_ref_from_latents.py``, so ``load_latent_judge`` / ``load_judge`` read them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import wan_ff  # noqa: F401  (sets up the LongLive import path)
from miniworld.posttrain.fd_loss import build_extractor
from miniworld.posttrain.latent_fd import SPACE, latent_features
from utils.wan_wrapper import WanVAEWrapper
from wan_ff import FRAMES_PER_BLOCK
from wan_ff.vae_decode import decode_frames


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out_prefix", required=True)
    p.add_argument("--grad_blocks", type=int, default=2)
    p.add_argument("--decode_warm", type=int, default=2)
    p.add_argument("--decode_latents", type=int, default=1)
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--dino_weights", default="weights/dinov2_vitb14_pretrain.pth")
    p.add_argument("--max_clips", type=int, default=0)
    p.add_argument("--skip_dino", action="store_true", help="latent statistics only (the DINOv2 ones do not depend on --grad_blocks)")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    clips = sorted(Path(args.data).glob("*.pt"))
    if args.max_clips:
        clips = clips[: args.max_clips]

    span = FRAMES_PER_BLOCK * args.grad_blocks
    dspan = args.decode_warm + args.decode_latents
    lat_dim = 2 * 2 * wan_ff.LATENT_CHANNELS
    lat_sums = torch.zeros(lat_dim, dtype=torch.float64, device=device)
    lat_outer = torch.zeros(lat_dim, lat_dim, dtype=torch.float64, device=device)
    windows = segments = 0
    vae = WanVAEWrapper().to(device, torch.bfloat16)
    extractor, dim, mean, std, hw = build_extractor("dinov2_b14", device, weights=args.dino_weights)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    sums = torch.zeros(dim, dtype=torch.float64, device=device)
    outer = torch.zeros(dim, dim, dtype=torch.float64, device=device)
    frames_total = 0

    for k, path in enumerate(clips, 1):
        lat = torch.load(path)["latents"]  # (T, C, H, W)
        # skip the first block, which the rollout always receives as real context
        for s in range(FRAMES_PER_BLOCK, lat.shape[0] - span + 1, span):
            seg = lat[s : s + span].permute(1, 0, 2, 3).unsqueeze(0).to(device).float()  # (1, C, T, H, W)
            feats = latent_features(seg, window=2, stride=1, drop_first=0).double()
            feats = feats - feats.mean(0, keepdim=True)  # clip-centred, as LatentFDJudge.features
            lat_sums += feats.sum(0)
            lat_outer += feats.T @ feats
            windows += feats.shape[0]
            segments += 1
        for s in range(FRAMES_PER_BLOCK, lat.shape[0] - dspan + 1, dspan) if not args.skip_dino else ():
            z = lat[s : s + dspan].unsqueeze(0).to(device, torch.bfloat16)
            frames = decode_frames(vae, z, warm=args.decode_warm, n=args.decode_latents, stride=args.frame_stride)
            x = torch.nn.functional.interpolate(frames, size=hw, mode="bilinear", antialias=True)
            feats = extractor(((x - mean_t) / std_t).float()).double()
            sums += feats.sum(0)
            outer += feats.T @ feats
            frames_total += feats.shape[0]
        if k % 100 == 0 or k == len(clips):
            print(f"[wan-ref] {k}/{len(clips)} clips, {segments} latent segments, {frames_total} frames", flush=True)

    lat_mu = lat_sums / windows
    lat_sigma = (lat_outer - windows * lat_mu.unsqueeze(1) * lat_mu.unsqueeze(0)) / (windows - 1)
    np.savez(
        f"{args.out_prefix}_latent_ms_w2_centred.npz",
        mu=lat_mu.cpu().numpy(), sigma=lat_sigma.cpu().numpy(), space=np.array(SPACE), window=np.array(2),
        stride=np.array(1), drop_first=np.array(0), windows=np.array(windows), clips=np.array(segments),
        dim=np.array(lat_dim), centred=np.array(True), span=np.array(span),
    )

    if args.skip_dino:
        print(f"[wan-ref] wrote {args.out_prefix}_latent_ms_w2_centred.npz ({segments} segments)", flush=True)
        return
    mu = sums / frames_total
    sigma = (outer - frames_total * mu.unsqueeze(1) * mu.unsqueeze(0)) / (frames_total - 1)
    np.savez(
        f"{args.out_prefix}_dinov2_b14.npz",
        mu=mu.cpu().numpy(), sigma=sigma.cpu().numpy(), space=np.array("dinov2_b14"),
        weights=np.array(str(Path(args.dino_weights).resolve())), frames=np.array(frames_total),
        clips=np.array(len(clips)), dim=np.array(dim), centred=np.array(False),
    )
    print(f"[wan-ref] wrote {args.out_prefix}_*.npz ({segments} segments, {frames_total} frames)", flush=True)


if __name__ == "__main__":
    main()
