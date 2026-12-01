"""Cache Sekai clips for Fréchet Forcing on LingBot-World 2.0.

Each clip (30 fps, 1800 frames) is resampled to 16 fps and resized to 464x832 as LingBot's
pipeline resizes its input image; the first ``--latents`` latents (4 * (latents - 1) + 1 frames)
are encoded with the Wan2.1 VAE. Stored with them, for the I2V and camera conditioning:

* ``y_head``: VAE latents of the first frame followed by black frames, as LingBot builds its
  image condition; from latent ``y_tail_from`` on they are constant (causal VAE on zeros), so only
  the head is stored and the trainer repeats its last latent;
* ``c2w`` (frames, 4, 4) OpenCV camera-to-world and ``K`` (4,) fx, fy, cx, cy in pixels of a
  464x832 frame, at the resampled frames;
* ``caption`` and its umT5 ``prompt_embeds`` (non-padded rows), as ``wan_ff.prepare_openvid``.

Runs with the LongLive wrappers (``wan_ff``); the VAE and text encoder are the same files.
Output: ``<out>/<stem>.pt``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import wan_ff  # noqa: F401  (LongLive import path)
from lingbot_ff import FPS, H, W
from lingbot_ff.sekai_actions import c2w_from_pose18
from utils.wan_wrapper import WanTextEncoder, WanVAEWrapper
from wan_ff.prepare_openvid import encode_caption

SRC_FPS = 30
Y_HEAD = 33  # latents of the image condition kept; checked constant from Y_TAIL_FROM on
Y_TAIL_FROM = 28  # the causal encoder settles on the black frames after ~30 latents


def load_frames(path: Path, n_frames: int) -> tuple[torch.Tensor, np.ndarray]:
    """``(n_frames, 3, H, W)`` in [-1, 1] at 16 fps, and the source frame indices."""
    from decord import VideoReader, cpu

    vr = VideoReader(str(path), ctx=cpu(0))
    idx = np.round(np.arange(n_frames) * (SRC_FPS / FPS)).astype(int)
    if idx[-1] >= len(vr):
        raise ValueError(f"{len(vr)} frames, need index {idx[-1]}")
    x = torch.from_numpy(vr.get_batch(idx.tolist()).asnumpy()).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(H, W), mode="bilinear", antialias=True, align_corners=False)
    return x * 2.0 - 1.0, idx


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/sekai_split/train")
    p.add_argument("--captions", default="data/sekai_processed/captions.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--latents", type=int, default=237, help="79 blocks; 945 frames (59 s) of the 60 s clips")
    p.add_argument("--max_clips", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)
    captions = {r["videoFile"].rsplit(".", 1)[0]: r["caption"] for r in csv.DictReader(open(args.captions))}
    stems = sorted(p.stem for p in (root / "videos").glob("*.mp4") if (root / "poses" / f"{p.stem}.pt").exists())
    if args.max_clips:
        # spread over the source videos rather than the first few
        stems = [stems[i] for i in np.unique(np.linspace(0, len(stems) - 1, args.max_clips).round().astype(int))]
    stems = stems[args.shard :: args.num_shards]
    n_frames = 4 * (args.latents - 1) + 1

    vae = WanVAEWrapper().to("cuda", torch.bfloat16)
    text = WanTextEncoder().to("cuda", torch.bfloat16).eval()
    done = 0
    for stem in stems:
        path = out / f"{stem}.pt"
        if path.exists():
            continue
        try:
            frames, idx = load_frames(root / "videos" / f"{stem}.mp4", n_frames)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {stem}: {exc}", flush=True)
            continue
        pose = torch.load(root / "poses" / f"{stem}.pt", weights_only=False)
        if len(pose) <= idx[-1]:
            print(f"[skip] {stem}: {len(pose)} poses", flush=True)
            continue
        video = frames.permute(1, 0, 2, 3).unsqueeze(0).to("cuda", torch.bfloat16)  # (1, 3, T, H, W)
        lat = vae.encode_to_latent(video)[0]  # (T_lat, 16, 58, 104)
        cond = torch.cat([video[:, :, :1], torch.zeros_like(video[:, :, 1 : 4 * (Y_HEAD - 1) + 1])], dim=2)
        y_head = vae.encode_to_latent(cond)[0]  # (Y_HEAD, 16, 58, 104)
        drift = (y_head[Y_TAIL_FROM:] - y_head[-1:]).abs().max().item()
        if drift > 5e-2:  # bf16 rounding of the encoder output
            raise RuntimeError(f"{stem}: image-condition latents not constant after {Y_TAIL_FROM} (max diff {drift})")
        k = pose[0, :4].double().numpy()
        torch.save(
            {
                "latents": lat.half().cpu(),
                "y_head": y_head.half().cpu(),
                "y_tail_from": Y_TAIL_FROM,
                "c2w": torch.from_numpy(c2w_from_pose18(pose[idx]).astype(np.float32)),
                "K": torch.tensor([k[0] * W, k[1] * H, k[2] * W, k[3] * H], dtype=torch.float32),
                "caption": captions.get(stem, ""),
                "prompt_embeds": encode_caption(text, captions.get(stem, "")),
                "source": stem,
            },
            path,
        )
        done += 1
        if done % 25 == 0:
            print(f"[sekai-lingbot] shard {args.shard}: {done} clips", flush=True)
    print(f"[sekai-lingbot] shard {args.shard} done: {done} new clips", flush=True)


if __name__ == "__main__":
    main()
