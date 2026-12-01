"""DOVER quality of saved MiniWorld rollouts in the paper's frame bins (a non-FD column for Table 1).

Each rollout is cut into the bins of ``--bins`` (1-based frame ranges); every bin is scored on
``--windows`` evenly spaced windows of ``--window`` frames and averaged over windows and rollouts.
DROID videos from scripts/eval_paper_droid.py hold [generated | real] side by side, so ``--split``
scores the left half and, with ``--gt``, the right half as the GT reference.

Usage:
  python scripts/eval/miniworld_dover.py --videos base=outputs/cvpr27/videos/droid/base ... \
      --split --gt --fps 15 --out outputs/cvpr27/videos/droid/dover.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np
from torchvision.io import read_video

from miniworld.eval.dover import DoverScorer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True, help="name=dir pairs of saved rollouts")
    p.add_argument("--dover_weights", default="../wan/weights/DOVER/DOVER.pth")
    p.add_argument("--bins", default="1-253,1021-1789,3001-4001")
    p.add_argument("--window", type=int, default=80)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--split", action="store_true", help="videos are [generated | real] side by side")
    p.add_argument("--gt", action="store_true", help="also score the real half (needs --split)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    return p.parse_args()


def windows(lo: int, hi: int, length: int, count: int) -> List[slice]:
    """``count`` evenly spaced windows of ``length`` frames inside the 1-based range [lo, hi]."""
    starts = np.linspace(lo - 1, max(lo - 1, hi - length), count).round().astype(int)
    return [slice(s, s + length) for s in starts]


def main() -> None:
    args = parse_args()
    bins = [tuple(int(x) for x in b.split("-")) for b in args.bins.split(",")]
    scorer = DoverScorer(args.dover_weights, device=args.device)
    sources = [tuple(v.split("=", 1)) for v in args.videos]
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, root in sources:
        halves = ["gen", "gt"] if args.gt else ["gen"]
        scores = {h: {f"{lo}-{hi}": [] for lo, hi in bins} for h in halves}
        files = sorted(glob.glob(os.path.join(root, "*.mp4")))
        for path in files:
            frames = read_video(path, pts_unit="sec", output_format="THWC")[0].numpy()
            if args.split:
                w = frames.shape[2] // 2
                parts = {"gen": frames[:, :, :w], "gt": frames[:, :, w:]}
            else:
                parts = {"gen": frames}
            for h in halves:
                for lo, hi in bins:
                    if hi > len(frames):
                        continue
                    for win in windows(lo, hi, args.window, args.windows):
                        scores[h][f"{lo}-{hi}"].append(scorer.score(parts[h][win], fps=args.fps)["dover"])
        results[name] = {
            h: {b: float(np.mean(v)) if v else float("nan") for b, v in per.items()} for h, per in scores.items()
        }
        results[name]["videos"] = len(files)
        print(f"{name:12s} videos={len(files):3d}  " + "  ".join(
            f"{b}: {results[name]['gen'][b]:.3f}" for b in results[name]["gen"]), flush=True)
        if args.gt:
            print(f"{'  GT':12s}               " + "  ".join(
                f"{b}: {results[name]['gt'][b]:.3f}" for b in results[name]["gt"]), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
