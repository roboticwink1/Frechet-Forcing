"""Cut the 2AFC clips of the human study (appendix) from the saved MiniWorld rollouts.

Every pair shows the same episode / clip and the same window from two models. Raters answer
"which looks more like real video" (no reference) and, where the real video covers the window,
"which follows the reference motion better" with the real clip shown as the reference.
DROID rollouts (scripts/eval_paper_droid.py) are [generated | real] side by side; Sekai rollouts
are generated only, and their reference is the source clip (frame i of the rollout is frame i of
the clip, which is 1,800 frames long).

Usage:
  python scripts/eval/human_study_clips.py --out outputs/cvpr27/human_study/clips
Writes <out>/{droid,sekai}/*.mp4 and <out>/manifest.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
from typing import Dict, List, Optional

V = "outputs/cvpr27/videos"
# domain -> (fps, opponents of ff, horizons {name: first frame (0-based)})
STUDY = {
    "droid": (15, ["base", "dmd"], {"short": 120, "long": 3600}),
    "sekai": (16, ["base"], {"short": 120, "mid": 1500, "long": 3600}),
}
SEKAI_GT = "data/sekai_split/eval/videos"
SEKAI_GT_FRAMES = 1789  # rollout frames with a real counterpart


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/cvpr27/human_study/clips")
    p.add_argument("--per_domain", type=int, default=16, help="episodes / clips per domain")
    p.add_argument("--length", type=int, default=120, help="frames per clip (8 s at 15-16 fps)")
    p.add_argument("--crf", type=int, default=26)
    return p.parse_args()


def cut(src: str, dst: str, start: int, length: int, fps: float, out_fps: int, vf: str, crf: int) -> None:
    """Re-encode ``length`` frames of ``src`` from frame ``start``, played back at ``out_fps``."""
    if os.path.exists(dst):
        return
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start / fps:.4f}", "-i", src,
           "-frames:v", str(length), "-vf", f"{vf},setpts=N/{out_fps}/TB", "-r", str(out_fps),
           "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", dst]
    subprocess.run(cmd, check=True)


def video_id(path: str, tag: str) -> str:
    return os.path.basename(path)[len(tag) + 1:-4]  # ff_ep055006.mp4 -> ep055006


def main() -> None:
    args = parse_args()
    stems = {str(c["index"]): c["stem"] for c in json.load(open("assets/sekai_clips_32.json"))}
    pairs: List[Dict[str, Optional[str]]] = []
    for domain, (fps, opponents, horizons) in STUDY.items():
        out = os.path.join(args.out, domain)
        os.makedirs(out, exist_ok=True)
        ids = sorted(video_id(p, "ff") for p in glob.glob(f"{V}/{domain}/ff/ff_*.mp4"))[:args.per_domain]
        crop = "crop=iw/2:ih:0:0" if domain == "droid" else "null"
        for vid in ids:
            for hname, start in horizons.items():
                clip = {}
                for tag in ["ff"] + opponents:
                    dst = f"{out}/{tag}_{vid}_{hname}.mp4"
                    cut(f"{V}/{domain}/{tag}/{tag}_{vid}.mp4", dst, start, args.length, fps, fps, crop, args.crf)
                    clip[tag] = dst
                ref = None
                if domain == "droid":
                    ref = f"{out}/real_{vid}_{hname}.mp4"
                    cut(f"{V}/droid/ff/ff_{vid}.mp4", ref, start, args.length, fps, fps, "crop=iw/2:ih:iw/2:0", args.crf)
                elif start + args.length <= SEKAI_GT_FRAMES:
                    ref = f"{out}/real_{vid}_{hname}.mp4"
                    src = f"{SEKAI_GT}/{stems[str(int(vid.replace('clip', '')))]}.mp4"
                    cut(src, ref, start, args.length, 30.0, fps, "scale=320:240", args.crf)  # the loader stretches to 320x240
                for tag in opponents:
                    pairs.append({
                        "id": f"{domain}_{vid}_{hname}_ff_vs_{tag}", "domain": domain, "horizon": hname,
                        "start_frame": start, "ff": os.path.relpath(clip["ff"], args.out),
                        "other": os.path.relpath(clip[tag], args.out), "other_tag": tag,
                        "ref": os.path.relpath(ref, args.out) if ref else None,
                    })
        print(f"{domain}: {len(ids)} videos, {sum(p['domain'] == domain for p in pairs)} pairs", flush=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(pairs, fh, indent=1)


if __name__ == "__main__":
    main()
