"""CLIP-FD reference for Table 3: VAE reconstructions of held-out real clips (OpenVid).

As in the paper, real references use VAE reconstructions so that the VAE gap does not
confound the comparison. Every 4th frame, CLIP ViT-B/16 pre-projection CLS features.
Writes ``mu``, ``sigma`` and the frame count to ``--out``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import wan_ff  # noqa: F401  (sets up the LongLive import path)
from miniworld.eval.horizon import vit_features
from miniworld.posttrain.fd_loss import build_local_vit
from utils.wan_wrapper import WanVAEWrapper


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="prepare_openvid.py held-out split")
    p.add_argument("--out", required=True)
    p.add_argument("--clip_weights", default="weights/vit_base_patch16_clip_224.openai.pth")
    p.add_argument("--stride", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda")
    vae = WanVAEWrapper().to(device, torch.bfloat16)
    model, dim, mean, std, hw = build_local_vit("clip_b16", args.clip_weights, device)
    assert dim == 768
    feats = []
    clips = sorted(Path(args.data).glob("*.pt"))
    for k, path in enumerate(clips, 1):
        lat = torch.load(path)["latents"].unsqueeze(0).to(device, torch.bfloat16)  # (1, T, C, h, w)
        rgb = vae.decode_to_pixel(lat)[0]  # (T_rgb, 3, H, W) in [-1, 1]
        u8 = ((rgb.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        feats.append(vit_features(model, mean, std, hw, u8[:: args.stride], device))
        if k % 50 == 0 or k == len(clips):
            print(f"[clip-ref] {k}/{len(clips)}", flush=True)
    f = np.concatenate(feats, 0).astype(np.float64)
    np.savez(args.out, mu=f.mean(0), sigma=np.cov(f, rowvar=False), frames=np.array(f.shape[0]), clips=np.array(len(clips)))
    print(f"[clip-ref] {f.shape[0]} frames from {len(clips)} clips -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
