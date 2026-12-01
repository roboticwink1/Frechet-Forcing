"""Split Sekai Game Walking into train and held-out sets by source video using symlinks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--pose_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=10, help="Hold out every Nth source video")
    ap.add_argument("--offset", type=int, default=5)
    args = ap.parse_args()

    videos = sorted(Path(args.data_root).glob("*.mp4"))
    pose_dir = Path(args.pose_dir)
    sources = sorted({p.stem.split("_")[0] for p in videos})
    held = {s for i, s in enumerate(sources) if i % args.every == args.offset % args.every}

    out = Path(args.out)
    counts = {"train": 0, "eval": 0}
    for split in counts:
        for sub in ("videos", "poses"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
    for video in videos:
        pose = pose_dir / f"{video.stem}.pt"
        if not pose.exists():
            continue
        split = "eval" if video.stem.split("_")[0] in held else "train"
        for src, dst in ((video, out / split / "videos" / video.name), (pose, out / split / "poses" / pose.name)):
            if not dst.exists():
                os.symlink(os.path.abspath(src), dst)
        counts[split] += 1
    manifest = {"held_out_sources": sorted(held), "clips": counts, "sources": len(sources)}
    (out / "split.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
