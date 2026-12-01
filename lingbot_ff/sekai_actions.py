"""Sekai held-out clips as LingBot-World 2.0 action folders.

LingBot reads ``<dir>/{image.jpg,poses.npy,intrinsics.npy,prompt.txt}``: OpenCV camera-to-world
poses (N, 4, 4), pinhole intrinsics (N, 4) as fx, fy, cx, cy in pixels of a 480x832 frame, one
pose per output frame. Sekai stores normalised intrinsics and OpenCV world-to-camera poses
(``miniworld.data.sekai``, layout ``(T, 18)``) at 30 fps; LingBot generates at 16 fps, so the
trajectory is taken every ``--stride`` frames.

Rollouts longer than a clip continue along the relative motion of the next held-out clips (as
the paper's Sekai protocol does after frame 1789); only the first clip has ground truth.

Usage: python -m lingbot_ff.sekai_actions --out outputs/cvpr27/lingbot/sekai_actions \
           --clips 0,5,10,15 --chain 4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

H, W = 480, 832


def c2w_from_pose18(pose: torch.Tensor) -> np.ndarray:
    pose = pose.double().numpy()
    w2c = np.tile(np.eye(4), (len(pose), 1, 1))
    w2c[:, :3, :] = pose[:, 6:18].reshape(-1, 3, 4)
    return np.linalg.inv(w2c)


def intrinsics_from_pose18(pose: torch.Tensor) -> np.ndarray:
    k = pose[:, :4].double().numpy()
    return np.stack([k[:, 0] * W, k[:, 1] * H, k[:, 2] * W, k[:, 3] * H], axis=1)


def chain(c2ws: list[np.ndarray]) -> np.ndarray:
    """Concatenate trajectories, each continuing from the last pose of the previous one."""
    out = [c2ws[0]]
    for nxt in c2ws[1:]:
        rel = np.linalg.inv(nxt[0]) @ nxt  # motion relative to its own first frame
        out.append(out[-1][-1] @ rel[1:])
    return np.concatenate(out)


def first_frame(video: Path) -> "PIL.Image.Image":
    import av
    from PIL import Image

    with av.open(str(video)) as f:
        frame = next(f.decode(video=0)).to_image()
    return frame.resize((W, H), Image.BICUBIC)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/sekai_split/eval")
    p.add_argument("--captions", default="data/sekai_processed/captions.csv")
    p.add_argument("--clips_file", default="assets/sekai_clips_32.json")
    p.add_argument("--clips", default="", help="comma-separated indices into --clips_file (default all)")
    p.add_argument("--chain", type=int, default=1, help="clips of motion per rollout (1 = ground truth only)")
    p.add_argument("--stride", type=int, default=2, help="frame stride from 30 fps (2 -> 15 fps)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    clips = json.load(open(args.clips_file))
    picks = [int(c) for c in args.clips.split(",") if c.strip()] or list(range(len(clips)))
    captions = {row["videoFile"].rsplit(".", 1)[0]: row["caption"] for row in csv.DictReader(open(args.captions))}
    root = Path(args.data_root)
    poses = {c["stem"]: torch.load(root / "poses" / f"{c['stem']}.pt", weights_only=False) for c in clips}

    for i in picks:
        stems = [clips[(i + j) % len(clips)]["stem"] for j in range(args.chain)]
        traj = chain([c2w_from_pose18(poses[s])[:: args.stride] for s in stems])
        stem = stems[0]
        d = Path(args.out) / stem
        d.mkdir(parents=True, exist_ok=True)
        first_frame(root / "videos" / f"{stem}.mp4").save(d / "image.jpg", quality=95)
        np.save(d / "poses.npy", traj.astype(np.float32))
        k = intrinsics_from_pose18(poses[stem][:: args.stride])
        np.save(d / "intrinsics.npy", np.resize(k, (len(traj), 4)).astype(np.float32))
        (d / "prompt.txt").write_text(captions.get(stem, "").strip())
        json.dump({"stems": stems, "stride": args.stride, "frames": len(traj),
                   "gt_frames": len(poses[stem][:: args.stride])}, open(d / "meta.json", "w"), indent=1)
        print(f"{stem}: {len(traj)} frames ({len(traj) / 16:.0f} s at 16 fps), chain {stems}")


if __name__ == "__main__":
    main()
