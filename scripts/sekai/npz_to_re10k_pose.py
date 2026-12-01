#!/usr/bin/env python3
"""Convert Sekai camera NPZ (normalized K + 4x4 extrinsics) to RE10K-like (T, 18) .pt."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def npz_to_pose18(npz_path: Path) -> torch.Tensor:
    d = np.load(npz_path)
    K = np.asarray(d["intrinsic"], dtype=np.float64)
    E = np.asarray(d["extrinsic"], dtype=np.float64)
    if E.ndim != 3 or E.shape[-2:] != (4, 4):
        raise ValueError(f"unexpected extrinsic shape {E.shape} in {npz_path}")
    t = E.shape[0]
    pose = np.zeros((t, 18), dtype=np.float32)
    pose[:, 0] = K[0, 0]
    pose[:, 1] = K[1, 1]
    pose[:, 2] = K[0, 2]
    pose[:, 3] = K[1, 2]
    pose[:, 6:18] = E[:, :3, :].reshape(t, 12)
    return torch.from_numpy(pose)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.npz_dir.rglob("*.npz"))
    for i, p in enumerate(files):
        pose = npz_to_pose18(p)
        out = args.out_dir / f"{p.stem}.pt"
        torch.save(pose, out)
        if (i + 1) % 50 == 0:
            print(f"converted {i+1}/{len(files)}", flush=True)
    print(f"done {len(files)} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
