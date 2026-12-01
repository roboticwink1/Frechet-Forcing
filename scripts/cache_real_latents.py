"""Encode a real-clip sample through Wan2.2 VAE once and save as a single tensor."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from einops import rearrange

from miniworld.data.droid import build_droid_dataset
from miniworld.data.mix import add_mix_dataset_args, build_configured_pose_dataset
from miniworld.vae.codec import load_wan22_vae, vae_encode


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    add_mix_dataset_args(ap)
    ap.add_argument("--dataset", choices=["sekai", "re10k", "mix", "droid"], default="sekai")
    ap.add_argument(
        "--episode_below", type=int, default=None,
        help="DROID: sample only episodes with a lower index (keeps held-out tail out).",
    )
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--pose_dir", default=None)
    ap.add_argument("--vae_checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--clips", type=int, default=512)
    ap.add_argument("--latent_frames", type=int, default=80)
    ap.add_argument("--resize_h", type=int, default=240)
    ap.add_argument("--resize_w", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action_camera_views", default="exterior_image_1_left")
    ap.add_argument("--action_keys", default="cartesian_position,gripper_position")
    return ap.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_raw_frames = 4 * (int(args.latent_frames) - 1) + 1
    if args.dataset == "droid":
        dataset = build_droid_dataset(
            args, num_frames=num_raw_frames, randomize=False, color_aug=False
        )
    else:
        dataset = build_configured_pose_dataset(
            args, num_frames=num_raw_frames, randomize=False, color_aug=False
        )
    vae = load_wan22_vae(args)

    gen = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=gen)[: min(int(args.clips), len(dataset))].tolist()

    latents = []
    for k, idx in enumerate(indices, 1):
        video = dataset[idx]["videos"].unsqueeze(0).to(device)
        z = vae_encode(vae, rearrange(video, "b t h w c -> b c t h w").contiguous())
        latents.append(z[:, :, : int(args.latent_frames)].squeeze(0).half().cpu())
        if k % 32 == 0 or k == len(indices):
            print(f"[CacheLatents] {k}/{len(indices)} clips", flush=True)

    stacked = torch.stack(latents)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": stacked,
            "indices": indices,
            "latent_frames": int(args.latent_frames),
            "resize_h": int(args.resize_h),
            "resize_w": int(args.resize_w),
        },
        out,
    )
    print(f"[CacheLatents] wrote {tuple(stacked.shape)} float16 -> {out}", flush=True)


if __name__ == "__main__":
    main()
