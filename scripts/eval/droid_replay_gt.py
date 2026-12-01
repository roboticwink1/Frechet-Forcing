"""Ground truth for the DROID replay protocol, shared by all compared models.

For each evaluation episode, stores the Wan2.2 VAE latents of the real episode and the
forward-backward frame index of the replay: ``<out_dir>/ep{idx:06d}.pt``. The metrics decode
the latents (VAE reconstruction, as for every real reference in the paper) and index them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from miniworld.data.droid import LeRobotActionDataset
from miniworld.eval.droid_replay import load_episode_list
from miniworld.vae.codec import load_wan22_vae, vae_encode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--episodes", default="assets/eval_splits/droid_replay_32.json")
    p.add_argument("--vae_checkpoint", default="checkpoints/Wan2.2_VAE.pth")
    p.add_argument("--out_dir", default="outputs/cvpr27/droid_replay/gt")
    p.add_argument("--total_latents", type=int, default=1024)
    p.add_argument("--resize_h", type=int, default=240)
    p.add_argument("--resize_w", type=int, default=320)
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotActionDataset(
        root=args.data_root, num_frames=1, frame_interval=1,
        resize_hw=(args.resize_h, args.resize_w), randomize=False, color_aug=False,
    )
    vae = load_wan22_vae(args)
    raw_frames = 4 * (args.total_latents - 1) + 1
    for ep in load_episode_list(args.episodes):
        path = out / f"ep{ep:06d}.pt"
        if path.exists():
            continue
        episode = dataset.load_episode(ep)
        replay = dataset.pingpong(episode, total_frames=raw_frames)
        video = episode["videos"].permute(3, 0, 1, 2).unsqueeze(0).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lat = vae_encode(vae, video)
        torch.save({"latents": lat.half().cpu(), "index": replay["index"]}, path)
        print(f"[gt] ep={ep}", flush=True)


if __name__ == "__main__":
    main()
