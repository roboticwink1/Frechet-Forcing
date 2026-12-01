"""Cache Wan2.1 VAE latents of real captioned OpenVid-1M clips.

Clips at least ``--seconds`` long are resized and centre-cropped to 480x832, resampled to
16 fps, and the first ``--latents`` latents (4 * (latents - 1) + 1 frames) are encoded.
Clips are split into train / held-out by a hash of the source YouTube id, so no source
video appears in both splits.

Output: ``<out>/{train,heldout}/<clip>.pt`` with ``latents`` (T, 16, 60, 104) fp16,
``caption`` and the umT5 ``prompt_embeds`` of the caption (non-padded rows, fp16), so that
training does not need the 11 GB text encoder on the GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import wan_ff  # noqa: F401  (sets up the LongLive import path)
from utils.wan_wrapper import WanTextEncoder, WanVAEWrapper

H, W, FPS = 480, 832, 16


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--zips", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--latents", type=int, default=42)
    p.add_argument("--seconds", type=float, default=11.0)
    p.add_argument("--heldout_frac", type=float, default=0.1)
    p.add_argument("--max_clips", type=int, default=4000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument(
        "--extra_heldout", type=int, default=0,
        help="Instead of the first --max_clips clips, add this many clips from the remaining ones whose "
        "source video has no clip in <out>/train to the held-out split (for the CLIP-FD reference)",
    )
    return p.parse_args()


def source_id(name: str) -> str:
    return name.rsplit("_", 2)[0]


def split_of(name: str, heldout_frac: float) -> str:
    h = int(hashlib.md5(source_id(name).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "heldout" if h < heldout_frac else "train"


def load_frames(data: bytes, src_fps: float, n_frames: int) -> torch.Tensor:
    """Decode, resample to 16 fps, resize and centre-crop to ``(n_frames, 3, 480, 832)`` in [-1, 1]."""
    import io

    from decord import VideoReader, cpu

    vr = VideoReader(io.BytesIO(data), ctx=cpu(0))
    idx = np.round(np.arange(n_frames) * (src_fps / FPS)).astype(int)
    if idx[-1] >= len(vr):
        raise ValueError("too short after resampling")
    x = torch.from_numpy(vr.get_batch(idx.tolist()).asnumpy()).permute(0, 3, 1, 2).float() / 255.0
    scale = max(H / x.shape[2], W / x.shape[3])
    size = (max(H, round(x.shape[2] * scale)), max(W, round(x.shape[3] * scale)))
    x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    top, left = (x.shape[2] - H) // 2, (x.shape[3] - W) // 2
    return x[:, :, top : top + H, left : left + W] * 2.0 - 1.0


@torch.no_grad()
def encode_caption(text, caption: str) -> torch.Tensor:
    """umT5 embedding of ``caption`` without the zero padding rows, fp16 on CPU."""
    emb = text([caption])["prompt_embeds"][0]
    n = int((emb.abs().sum(-1) > 0).sum())
    return emb[:n].half().cpu()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out = Path(args.out)
    for s in ("train", "heldout"):
        (out / s).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    df = df[df["seconds"] >= args.seconds].set_index("video")
    n_frames = 4 * (args.latents - 1) + 1

    vae = WanVAEWrapper().to("cuda", torch.bfloat16)
    text = WanTextEncoder().to("cuda", torch.bfloat16).eval()
    done = 0
    members = []
    for zp in args.zips:
        with zipfile.ZipFile(zp) as zf:
            members += [(zp, m) for m in zf.namelist() if Path(m).name in df.index]
    members = sorted(members, key=lambda x: Path(x[1]).name)
    if args.extra_heldout:
        train_sources = {source_id(p.stem + ".mp4") for p in (out / "train").glob("*.pt")}
        rest = [m for m in members[args.max_clips :] if source_id(Path(m[1]).name) not in train_sources]
        members = rest[: args.extra_heldout][args.shard :: args.num_shards]
    else:
        members = members[: args.max_clips][args.shard :: args.num_shards]
    print(f"[openvid] {len(members)} long clips in this shard", flush=True)

    handles = {zp: zipfile.ZipFile(zp) for zp in args.zips}  # parse each 30 GB central directory once
    for zp, m in members:
        name = Path(m).name
        split = "heldout" if args.extra_heldout else split_of(name, args.heldout_frac)
        path = out / split / f"{Path(name).stem}.pt"
        if path.exists():
            continue
        row = df.loc[name]
        try:
            frames = load_frames(handles[zp].read(m), float(row["fps"]), n_frames)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {name}: {exc}", flush=True)
            continue
        video = frames.permute(1, 0, 2, 3).unsqueeze(0).to("cuda", torch.bfloat16)  # (1, 3, T, H, W)
        lat = vae.encode_to_latent(video)[0]  # (T_lat, 16, 60, 104)
        torch.save(
            {"latents": lat.half().cpu(), "caption": str(row["caption"]), "source": name,
             "prompt_embeds": encode_caption(text, str(row["caption"]))},
            path,
        )
        done += 1
        if done % 50 == 0:
            print(f"[openvid] shard {args.shard}: {done} clips", flush=True)

    index = {s: sorted(p.stem for p in (out / s).glob("*.pt")) for s in ("train", "heldout")}
    (out / f"index_shard{args.shard}.json").write_text(json.dumps({k: len(v) for k, v in index.items()}))
    print(f"[openvid] done: {done} new clips", flush=True)


if __name__ == "__main__":
    main()
