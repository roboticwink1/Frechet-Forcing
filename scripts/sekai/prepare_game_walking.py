#!/usr/bin/env python3
"""Extract Sekai Game Walking archive and convert camera NPZs to RE10K (T, 18) poses."""
from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch


def npz_to_pose18(npz_path: Path) -> torch.Tensor:
    d = np.load(npz_path)
    K = np.asarray(d["intrinsic"], dtype=np.float64)
    E = np.asarray(d["extrinsic"], dtype=np.float64)
    if E.ndim != 3 or E.shape[-2:] != (4, 4):
        raise ValueError(f"unexpected extrinsic shape {E.shape} in {npz_path}")
    t = int(E.shape[0])
    pose = np.zeros((t, 18), dtype=np.float32)
    pose[:, 0] = K[0, 0]
    pose[:, 1] = K[1, 1]
    pose[:, 2] = K[0, 2]
    pose[:, 3] = K[1, 2]
    pose[:, 6:18] = E[:, :3, :].reshape(t, 12)
    return torch.from_numpy(pose)


def extract_zip(zip_path: Path, videos: Path, cameras: Path) -> tuple[int, int]:
    videos.mkdir(parents=True, exist_ok=True)
    cameras.mkdir(parents=True, exist_ok=True)
    n_vid = n_cam = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
        for i, info in enumerate(members, 1):
            name = Path(info.filename).name
            if name.endswith(".mp4"):
                dest = videos / name
            elif name.endswith(".npz"):
                dest = cameras / name
            else:
                continue
            if dest.exists() and dest.stat().st_size == info.file_size:
                if name.endswith(".mp4"):
                    n_vid += 1
                else:
                    n_cam += 1
                continue
            tmp = dest.with_suffix(dest.suffix + ".partial")
            with zf.open(info, "r") as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
            tmp.replace(dest)
            if name.endswith(".mp4"):
                n_vid += 1
            else:
                n_cam += 1
            if i % 50 == 0 or i == len(members):
                print(f"[extract] {i}/{len(members)} videos={n_vid} cameras={n_cam}", flush=True)
    return n_vid, n_cam


def convert_poses(cameras: Path, poses: Path) -> int:
    poses.mkdir(parents=True, exist_ok=True)
    files = sorted(cameras.glob("*.npz"))
    for i, src in enumerate(files, 1):
        dest = poses / f"{src.stem}.pt"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        torch.save(npz_to_pose18(src), dest)
        if i % 100 == 0 or i == len(files):
            print(f"[pose] {i}/{len(files)}", flush=True)
    return len(files)


def copy_csv(src: Path, dest: Path) -> None:
    if not src.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    with dest.open() as f:
        n = sum(1 for _ in csv.reader(f)) - 1
    print(f"[csv] {dest} rows={n}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True, help="Path to sekai-game-walking.zip")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for extracted dataset")
    ap.add_argument("--csv", type=Path, default=None, help="Optional path to sekai-game-walking.csv")
    ap.add_argument("--delete-archives", action="store_true", default=False)
    ap.add_argument("--keep-archives", action="store_true", default=True)
    args = ap.parse_args()

    videos = args.out / "videos"
    cameras = args.out / "cameras"
    poses = args.out / "poses"
    print(f"[prepare] zip={args.zip} out={args.out}", flush=True)
    n_vid, n_cam = extract_zip(args.zip, videos, cameras)
    n_pose = convert_poses(cameras, poses)
    if args.csv is not None:
        copy_csv(args.csv, args.out / "captions.csv")
    print(f"[prepare] videos={n_vid} cameras={n_cam} poses={n_pose}", flush=True)

    if args.keep_archives or not args.delete_archives:
        return
    if args.zip.exists():
        args.zip.unlink()


if __name__ == "__main__":
    main()
