"""Long-horizon drift of LingBot-World rollouts on the Sekai held-out clips.

Per time window, pooled over clips: CLIP-FD to the Sekai training-frame Gaussian (the paper's
Sekai CLIP-FD reference), and per-clip luma and Laplacian energy as ratios to the clip's ground
truth over the recorded part (the first ``gt_frames`` of ``meta.json``, 56 s). The ground-truth row
is the same CLIP-FD on the recorded frames (30 fps taken every ``stride`` frames, as the rollout).

Usage: python -m lingbot_ff.drift_probe --videos outputs/cvpr27/lingbot/probe \
           --actions outputs/cvpr27/lingbot/sekai_actions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from miniworld.eval.paper import embed_strided, frechet_to_ref, laplacian_energy, luma_series
from miniworld.posttrain.fd_loss import build_local_vit

FPS = 16
WINDOWS = [(0, 4), (4, 16), (16, 56), (56, 112), (112, 168), (168, 225)]


def read_frames(path: Path, stride: int = 1, limit: int | None = None, size=(464, 832)) -> torch.Tensor:
    import av

    out = []
    with av.open(str(path)) as f:
        for i, frame in enumerate(f.decode(video=0)):
            if limit is not None and len(out) >= limit:
                break
            if i % stride:
                continue
            img = frame.to_ndarray(format="rgb24", width=size[1], height=size[0])
            out.append(torch.from_numpy(img))
    return torch.stack(out).permute(0, 3, 1, 2).float().div_(255)


def sharpness(frames: torch.Tensor, device, chunk: int = 256) -> torch.Tensor:
    return torch.cat([laplacian_energy(frames[i:i + chunk].to(device)).cpu() for i in range(0, len(frames), chunk)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True)
    p.add_argument("--actions", required=True)
    p.add_argument("--gt_root", default="data/sekai_split/eval/videos")
    p.add_argument("--clip_checkpoint", default="weights/vit_base_patch16_clip_224.openai.pth")
    p.add_argument("--clip_ref", default="stats/sekai_train_recon_dc4s2.clip_b16.npz")
    p.add_argument("--embed_stride", type=int, default=8)
    p.add_argument("--out", default=None, help="results json (default <videos>/drift.json)")
    args = p.parse_args()

    device = torch.device("cuda")
    net = build_local_vit("clip_b16", args.clip_checkpoint, device)
    clip = (net[0], net[2], net[3], net[4])
    ref = np.load(args.clip_ref)
    feats = {w: [] for w in WINDOWS}
    gt_feats = {w: [] for w in WINDOWS}
    luma, sharp = {w: [] for w in WINDOWS}, {w: [] for w in WINDOWS}

    videos = sorted(Path(args.videos).glob("0*.mp4"))
    for v in videos:
        meta = json.load(open(Path(args.actions) / v.stem / "meta.json"))
        gen = read_frames(v)
        gt = read_frames(Path(args.gt_root) / f"{v.stem}.mp4", stride=meta["stride"])
        n_gt = min(len(gt), meta["gt_frames"])
        with torch.no_grad():
            g_luma, g_sharp = luma_series(gt[:n_gt]), sharpness(gt[:n_gt], device)
            p_luma, p_sharp = luma_series(gen), sharpness(gen, device)
            for w in WINDOWS:
                a, b = w[0] * FPS, min(w[1] * FPS, len(gen))
                if a >= b:
                    continue
                feats[w].append(embed_strided(clip, gen[a:b], args.embed_stride)[0])
                # ratios to the clip's own recorded frames over the recorded part
                luma[w].append(float(p_luma[a:b].mean() / g_luma.mean()))
                sharp[w].append(float(p_sharp[a:b].mean() / g_sharp.mean()))
                if b <= n_gt:
                    gt_feats[w].append(embed_strided(clip, gt[a:b], args.embed_stride)[0])
        print(f"{v.stem}: {len(gen)} frames, gt {n_gt}", flush=True)

    table = {}
    for w in WINDOWS:
        key = f"{w[0]}-{w[1]}s"
        table[key] = {
            "clip_fd": frechet_to_ref(torch.cat(feats[w]), ref["mu"], ref["sigma"]) if feats[w] else None,
            "clip_fd_gt": frechet_to_ref(torch.cat(gt_feats[w]), ref["mu"], ref["sigma"]) if gt_feats[w] else None,
            "luma_ratio": float(np.median(luma[w])) if luma[w] else None,
            "sharp_ratio": float(np.median(sharp[w])) if sharp[w] else None,
            "clips": len(feats[w]),
        }
    out = Path(args.out or Path(args.videos) / "drift.json")
    json.dump({"videos": str(args.videos), "windows": table}, open(out, "w"), indent=1)
    print(f"{'window':>10} {'CLIP-FD':>8} {'GT':>8} {'luma':>6} {'sharp':>6} clips")
    for k, r in table.items():
        fmt = lambda x, f: (f % x) if x is not None else "—"
        print(f"{k:>10} {fmt(r['clip_fd'], '%8.1f')} {fmt(r['clip_fd_gt'], '%8.1f')} "
              f"{fmt(r['luma_ratio'], '%6.2f')} {fmt(r['sharp_ratio'], '%6.2f')} {r['clips']}")


if __name__ == "__main__":
    main()
