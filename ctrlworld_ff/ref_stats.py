"""Reference statistics for Fréchet Forcing on Ctrl-World from ``prepare_droid.py`` episodes.

* latent (L_ctx): clip-centred moments of 2-latent windows over real segments of
  ``4 * grad_calls`` consecutive 5 Hz frames (the new frames of the graded calls), the three
  views' latents as 12 channels (``train.views_as_channels``);
* DINOv2 (L_real): marginal moments of the per-view frames of those segments, decoded by SVD's
  temporal decoder exactly as in training (``train.decode_views``), over all views and for each
  view separately (``<prefix>_dinov2_b14_<view>.npz``, for ``train.py --dino_stats`` with three files).

Outputs use the formats ``load_latent_judge`` / ``load_judge`` read.

Usage: CUDA_VISIBLE_DEVICES=0 python -m ctrlworld_ff.ref_stats --data ../ctrl-world/data/droid_train --out_prefix stats/ctrlworld_droid
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ctrlworld_ff import CTRLWORLD_ROOT, NUM_FRAMES, VIEW_NAMES
from ctrlworld_ff.train import decode_views, views_as_channels
from miniworld.posttrain.fd_loss import build_extractor
from miniworld.posttrain.latent_fd import SPACE, latent_features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out_prefix", required=True)
    p.add_argument("--grad_calls", type=int, default=1)
    p.add_argument("--svd", default=f"{CTRLWORLD_ROOT}/weights/svd")
    p.add_argument("--dino_weights", default="weights/dinov2_vitb14_pretrain.pth")
    p.add_argument("--max_episodes", type=int, default=0)
    p.add_argument("--dino_every", type=int, default=2, help="decode every n-th segment for the DINOv2 moments")
    args = p.parse_args()

    from diffusers.models import AutoencoderKLTemporalDecoder

    device = torch.device("cuda")
    episodes = sorted(Path(args.data).glob("ep*.pt"))
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.svd, subfolder="vae").to(device, torch.bfloat16).eval()
    scaling = float(vae.config.scaling_factor)
    span = (NUM_FRAMES - 1) * args.grad_calls
    extractor, dim, mean, std, hw = build_extractor("dinov2_b14", device, weights=args.dino_weights)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    lat_dim = 2 * 2 * 12
    lat_sums = torch.zeros(lat_dim, dtype=torch.float64, device=device)
    lat_outer = torch.zeros(lat_dim, lat_dim, dtype=torch.float64, device=device)
    sums = torch.zeros(len(VIEW_NAMES), dim, dtype=torch.float64, device=device)
    outer = torch.zeros(len(VIEW_NAMES), dim, dim, dtype=torch.float64, device=device)
    windows = segments = frames_total = 0
    with torch.no_grad():
        for k, path in enumerate(episodes, 1):
            lat = torch.load(path)["latents"].to(device, torch.float32)
            # frame 0 is the rollout's real start; segments of new frames begin after it
            for n, s in enumerate(range(1, lat.shape[0] - span + 1, span)):
                seg = lat[s : s + span]
                feats = latent_features(views_as_channels(seg[None]), window=2, stride=1, drop_first=0).double()
                feats = feats - feats.mean(0, keepdim=True)
                lat_sums += feats.sum(0)
                lat_outer += feats.T @ feats
                windows += feats.shape[0]
                segments += 1
                if n % args.dino_every:
                    continue
                x = torch.nn.functional.interpolate(decode_views(vae, seg, scaling), size=hw, mode="bilinear", antialias=True)
                f = extractor(((x - mean_t) / std_t).float()).double().view(len(VIEW_NAMES), span, dim)
                sums += f.sum(1)
                outer += f.transpose(1, 2) @ f
                frames_total += span
            if k % 100 == 0 or k == len(episodes):
                print(f"[ctrlworld-ref] {k}/{len(episodes)} episodes, {segments} segments, {frames_total} frames per view", flush=True)

    lat_mu = lat_sums / windows
    lat_sigma = (lat_outer - windows * lat_mu.unsqueeze(1) * lat_mu.unsqueeze(0)) / (windows - 1)
    np.savez(
        f"{args.out_prefix}_latent_ms_w2_centred.npz",
        mu=lat_mu.cpu().numpy(), sigma=lat_sigma.cpu().numpy(), space=np.array(SPACE), window=np.array(2),
        stride=np.array(1), drop_first=np.array(0), windows=np.array(windows), clips=np.array(segments),
        dim=np.array(lat_dim), centred=np.array(True), span=np.array(span),
    )
    def save_dino(path: str, s: torch.Tensor, o: torch.Tensor, n: int) -> None:
        mu = s / n
        sigma = (o - n * mu.unsqueeze(1) * mu.unsqueeze(0)) / (n - 1)
        np.savez(
            path, mu=mu.cpu().numpy(), sigma=sigma.cpu().numpy(), space=np.array("dinov2_b14"),
            weights=np.array(str(Path(args.dino_weights).resolve())), frames=np.array(n),
            clips=np.array(len(episodes)), dim=np.array(dim), centred=np.array(False),
        )

    save_dino(f"{args.out_prefix}_dinov2_b14.npz", sums.sum(0), outer.sum(0), frames_total * len(VIEW_NAMES))
    for v, name in enumerate(VIEW_NAMES):
        save_dino(f"{args.out_prefix}_dinov2_b14_{name}.npz", sums[v], outer[v], frames_total)
    print(f"[ctrlworld-ref] wrote {args.out_prefix}_*.npz ({segments} segments, {frames_total} frames per view)", flush=True)


if __name__ == "__main__":
    main()
