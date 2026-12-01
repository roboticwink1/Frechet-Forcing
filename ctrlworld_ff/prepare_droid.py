"""Cache DROID training episodes in Ctrl-World's format for Fréchet Forcing.

Each DreamZero-DROID episode with all three cameras becomes ``<out>/ep{episode:06d}.pt``:
``latents`` (T, 4, 72, 40) fp16, the three views' SVD latents stacked vertically at 5 Hz (frames
resized to 192x320 and encoded as Ctrl-World's ``extract_latent.py`` does), ``states`` (T, 7) the
end-effector state of those frames, and ``text`` the instruction. Episodes 0..4999 are training
data for MiniWorld as well; the evaluation episodes are 55000+.

Usage: CUDA_VISIBLE_DEVICES=0 python -m ctrlworld_ff.prepare_droid --out ../ctrl-world/data/droid_train --shard 0 --num_shards 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ctrlworld_ff import RGB_SKIP, VIEWS
from ctrlworld_ff.rollout import droid_episode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="data/droid")
    p.add_argument("--svd", default=None, help="SVD diffusers directory (default: the Ctrl-World checkout's weights/svd)")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, default=5000, help="episodes first..last-1")
    p.add_argument("--min_frames", type=int, default=30, help="at 5 Hz")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    from diffusers.models import AutoencoderKLTemporalDecoder

    from ctrlworld_ff import CTRLWORLD_ROOT

    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(args.svd or f"{CTRLWORLD_ROOT}/weights/svd", subfolder="vae").to(device).eval()
    tasks = {}
    with open(Path(args.data_root) / "meta" / "episodes.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            tasks[int(rec["episode_index"])] = (rec.get("tasks") or [""])[0]

    root = Path(args.data_root)
    done = skipped = 0
    for ep in range(args.first + args.shard, args.last, args.num_shards):
        dst = out / f"ep{ep:06d}.pt"
        if dst.exists():
            continue
        chunk = ep // 1000
        if not all((root / f"videos/chunk-{chunk:03d}/observation.images.{v}/episode_{ep:06d}.mp4").exists() for v in VIEWS):
            skipped += 1
            continue
        data = droid_episode(args.data_root, ep)
        frames = data["videos"][:, ::RGB_SKIP]
        if frames.shape[1] < args.min_frames:
            skipped += 1
            continue
        with torch.no_grad():
            lat = []
            for view in frames:
                z = [vae.encode(view[i : i + 64].to(device)).latent_dist.sample() for i in range(0, len(view), 64)]
                lat.append(torch.cat(z) * vae.config.scaling_factor)
        torch.save({"latents": torch.cat(lat, dim=2).half().cpu(), "states": torch.from_numpy(data["states"][::RGB_SKIP]).float(),
                    "text": tasks.get(ep, ""), "episode": ep}, dst)
        done += 1
        if done % 100 == 0:
            print(f"[ctrlworld-prepare] shard {args.shard}: {done} episodes ({skipped} skipped)", flush=True)
    print(f"[ctrlworld-prepare] shard {args.shard} finished: {done} episodes, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
