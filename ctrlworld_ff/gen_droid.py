"""Ctrl-World rollouts for the DROID reversal-replay protocol (``scripts/eval_paper_droid.py``).

Same 32 held-out episodes and the same command stream as the MiniWorld evaluation: each episode is
replayed forwards, backwards, forwards, ... (``pingpong_index``) to 4001 frames at DROID's 15 Hz,
which Ctrl-World follows at its 5 Hz, i.e. 1334 frames. The command is the recorded end-effector
state of the frame to be shown (Ctrl-World is state-conditioned). Rollouts start from the
episode's first frame in all three views; the instruction is the episode's task.

Output: ``<out>/ep{episode:06d}.mp4``, the three views stacked (576x320), 5 fps, lossless, and
``ep{episode:06d}.json`` with the 15 Hz source frame of every generated frame.

Usage: CUDA_VISIBLE_DEVICES=0 python -m ctrlworld_ff.gen_droid --ckpt <ctrl-world .pt> --out <dir> --shard 0 --num_shards 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ctrlworld_ff import RGB_SKIP
from ctrlworld_ff.rollout import CtrlWorldPaths, CtrlWorldRunner, droid_episode, frames_5hz, load_ctrlworld, rollout
from miniworld.data.droid import pingpong_index


def save(path: Path, frames: torch.Tensor, fps: int = 5) -> None:
    import torchvision

    tmp = path.with_suffix(".tmp.mp4")
    torchvision.io.write_video(str(tmp), frames.permute(0, 2, 3, 1).contiguous(), fps=fps,
                               video_codec="libx264rgb", options={"crf": "0", "preset": "veryfast"})
    tmp.rename(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--episodes", default="assets/droid_episodes_32.json")
    p.add_argument("--total_frames", type=int, default=4001, help="at 15 Hz")
    p.add_argument("--limit", type=int, default=0, help="episodes to run (0: all); for smoke tests")
    p.add_argument("--max_frames", type=int, default=0, help="cap on generated 5 Hz frames; for smoke tests")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = json.loads(Path(args.episodes).read_text())
    if args.limit:
        episodes = episodes[: args.limit]
    paths = CtrlWorldPaths(ckpt=args.ckpt)
    model, margs = load_ctrlworld(paths, device, steps=args.steps)
    runner = CtrlWorldRunner(model, margs, paths.stat)

    for order, meta in enumerate(episodes):
        if order % args.num_shards != args.shard:
            continue
        ep = int(meta["episode"])
        if (out / f"ep{ep:06d}.mp4").exists():
            continue
        data = droid_episode(args.data_root, ep)
        index = frames_5hz(pingpong_index(len(data["states"]), args.total_frames))
        if args.max_frames:
            index = index[: args.max_frames]
        first = runner.encode(data["videos"][:, :1].to(device))[0]
        torch.manual_seed(args.seed * 100003 + ep)
        lat = rollout(runner, first, data["states"][index], meta.get("task") or None, len(index))
        save(out / f"ep{ep:06d}.mp4", runner.decode(lat))
        (out / f"ep{ep:06d}.json").write_text(json.dumps({"episode": ep, "task": meta.get("task", ""),
                                                          "source_frame": index.tolist(), "rgb_skip": RGB_SKIP}))
        print(f"[ctrlworld-droid] shard {args.shard}: episode {ep} done ({len(index)} frames)", flush=True)


if __name__ == "__main__":
    main()
