"""Table 3 metrics for long text-to-video rollouts on Wan2.1 (one directory per method).

For every horizon H (5 s, 60 s, 240 s), pooled over the prompts:
  * window for CLIP-FD / flicker / brightness: the last min(``--window_s``, H) seconds before H
    (default 20 s, so that 64 videos give ~5k frames for a 768-d covariance); DOVER and VBench
    use the last ``--quality_window_s`` seconds (default 5 s);
  * CLIP-FD: every ``--clip_stride``-th frame (default 4), CLIP ViT-B/16 pre-projection CLS, FD against precomputed
    real-video statistics (``--clip_ref``: VAE reconstructions of held-out OpenVid clips;
    there is no per-prompt ground truth in text-to-video);
  * flicker: block-boundary flicker with 3-latent blocks (same definition for every method);
  * self-referenced CLIP drift (no dependence on how close the prompts are to OpenVid): ``clip_fd_self``
    is the FD between the pooled window features and the pooled features of the first ``--window_s``
    seconds of the same videos; ``clip_cos_drift`` is the median over videos of 1 - cos between the
    mean CLIP feature of the window and that of the video's own first ``--window_s`` seconds;
  * brightness drift: |mean luma of the window / mean luma of the first 5 s - 1| (median);
  * DOVER (with --dover_weights): technical / aesthetic / fused quality of each window (mean);
  * VBench (with --vbench): imaging quality, motion smoothness, temporal flickering and dynamic
    degree of each window in custom-input mode; ``vbench_q`` averages the first three (dynamic
    degree measures motion, not quality, and is reported separately). Dimensions that
    rely on DINO / CLIP features (which Fréchet Forcing optimises) are deliberately left out.
Writes ``<dir>/metrics.json``. Videos are matched to prompts by their file names.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from miniworld.eval.horizon import flicker_terms, luma, vit_features
from miniworld.posttrain.fd_loss import build_local_vit
from scipy import linalg

FPS = 16
WINDOW_S = 5
VBENCH_DIMS = ["imaging_quality", "motion_smoothness", "temporal_flickering", "dynamic_degree"]


def vbench_scores(window_dir: Path, name: str) -> dict:
    """Mean VBench score per dimension over the window videos in ``window_dir``."""
    import vbench
    from vbench import VBench

    info = Path(vbench.__file__).parent / "VBench_full_info.json"
    bench = VBench(torch.device("cuda"), str(info), str(window_dir))
    bench.evaluate(videos_path=str(window_dir), name=name, dimension_list=VBENCH_DIMS, mode="custom_input")
    res = json.loads((window_dir / f"{name}_eval_results.json").read_text())
    out = {f"vbench_{d}": float(res[d][0]) for d in VBENCH_DIMS}
    # dynamic degree measures the amount of motion, not quality: reported, not averaged
    out["vbench_q"] = float(np.mean([out[f"vbench_{d}"] for d in VBENCH_DIMS if d != "dynamic_degree"]))
    return out


def prompt_index(path: Path) -> int:
    """wan_ff.generate: {idx:03d}.mp4; LongLive: rank{r}-{idx}-{s}_*.mp4; Self Forcing / Rolling Forcing: {idx}-{s}_*.mp4;
    CausVid shards: shard{k}/long_video_output_{i}.mp4 with idx = k + i * num_shards."""
    name = path.name
    m = re.fullmatch(r"(\d{3})\.mp4", name)  # wan_ff.generate
    if m:
        return int(m.group(1))
    m = re.match(r"rank\d+-(\d+)-\d+_", name) or re.match(r"(\d+)-\d+_", name)
    if m:
        return int(m.group(1))
    m = re.match(r"long_video_output_(\d+)\.mp4", name)
    if m:
        shard = int(re.match(r"shard(\d+)", path.parent.name).group(1))
        n = len(list(path.parent.parent.glob("shard*")))
        return shard + int(m.group(1)) * n
    raise ValueError(f"cannot map {path} to a prompt")


def read_video(path: Path) -> np.ndarray:
    import imageio.v3 as iio

    return iio.imread(path, plugin="pyav")


def fd_to_ref(feats: np.ndarray, mu_r: np.ndarray, sigma_r: np.ndarray, eps: float = 1e-6) -> float:
    mu, sigma = feats.mean(0), np.cov(feats.astype(np.float64), rowvar=False)
    covmean, _ = linalg.sqrtm(sigma @ sigma_r, disp=False)
    if not np.isfinite(covmean).all():
        off = np.eye(sigma.shape[0]) * eps
        covmean = linalg.sqrtm((sigma + off) @ (sigma_r + off))
    return float(((mu - mu_r) ** 2).sum() + np.trace(sigma + sigma_r - 2 * covmean.real))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video_dir", required=True)
    p.add_argument("--horizons", default="5,60,240", help="seconds")
    p.add_argument("--clip_ref", default=None, help="npz with mu/sigma of real reference frames")
    p.add_argument("--clip_weights", default="weights/vit_base_patch16_clip_224.openai.pth")
    p.add_argument("--num_prompts", type=int, default=64)
    p.add_argument("--dover_weights", default=None)
    p.add_argument("--vbench", action="store_true")
    p.add_argument("--window_s", type=float, default=20)
    p.add_argument("--quality_window_s", type=float, default=5)
    p.add_argument("--clip_stride", type=int, default=4)
    args = p.parse_args()

    root = Path(args.video_dir)
    videos = {}
    for v in sorted(root.rglob("*.mp4")):
        if v.name.startswith(".") or "windows" in v.parts:  # partial writes / metric windows
            continue
        videos[prompt_index(v)] = v
    missing = sorted(set(range(args.num_prompts)) - set(videos))
    device = torch.device("cuda")
    model, dim, mean, std, hw = build_local_vit("clip_b16", args.clip_weights, device)
    assert dim == 768
    ref = np.load(args.clip_ref) if args.clip_ref else None
    dover = None
    if args.dover_weights:
        from miniworld.eval.dover import DoverScorer

        dover = DoverScorer(args.dover_weights)

    horizons = [int(h) for h in args.horizons.split(",")]
    feats = {h: [] for h in horizons}
    early = []
    cos_drift = {h: [] for h in horizons}
    flick = {h: [] for h in horizons}
    drift = {h: [] for h in horizons}
    quality = {h: [] for h in horizons}
    lengths = []
    for idx in sorted(videos):
        frames = read_video(videos[idx])
        lengths.append(len(frames))
        y0 = luma(frames[: WINDOW_S * FPS]).mean()
        f0 = vit_features(model, mean, std, hw, frames[: int(args.window_s * FPS) : args.clip_stride], device)
        early.append(f0)
        m0 = f0.mean(0) / np.linalg.norm(f0.mean(0))
        for h in horizons:
            e = min(h * FPS, len(frames))
            s = max(0, e - int(min(args.window_s, h) * FPS))
            if h * FPS > len(frames) + 2 * FPS:  # video clearly shorter than this horizon
                continue
            win = frames[s:e]
            qwin = frames[max(0, e - int(args.quality_window_s * FPS)) : e]
            fw = vit_features(model, mean, std, hw, win[:: args.clip_stride], device)
            feats[h].append(fw)
            cos_drift[h].append(1.0 - float(fw.mean(0) @ m0 / np.linalg.norm(fw.mean(0))))
            ft = flicker_terms(win, s, chunk_latents=3)
            flick[h].append(ft["boundary"].mean() / max(ft["within"].mean(), 1e-8))
            drift[h].append(abs(luma(win).mean() / max(y0, 1e-8) - 1.0))
            if dover is not None:
                quality[h].append(dover.score(qwin))
            if args.vbench:
                from miniworld.eval.dover import write_mp4

                wdir = root / "windows" / f"{h}s"
                wdir.mkdir(parents=True, exist_ok=True)
                write_mp4(wdir / f"{idx:03d}.mp4", qwin, FPS)

    table = {}
    f_early = np.concatenate(early, 0)
    for h in horizons:
        if not feats[h]:
            continue
        f = np.concatenate(feats[h], 0)
        table[f"{h}s"] = {
            "clip_fd": fd_to_ref(f, ref["mu"], ref["sigma"]) if ref is not None else None,
            "clip_fd_self": fd_to_ref(f, f_early.mean(0), np.cov(f_early.astype(np.float64), rowvar=False)),
            "clip_cos_drift": float(np.median(cos_drift[h])),
            "flicker": float(np.exp(np.log(flick[h]).mean())),
            "brightness_drift": float(np.median(drift[h])),
            **({k: float(np.mean([q[k] for q in quality[h]])) for k in quality[h][0]} if quality[h] else {}),
            **(vbench_scores(root / "windows" / f"{h}s", f"{h}s") if args.vbench else {}),
            "num_videos": len(feats[h]),
            "num_clip_frames": int(f.shape[0]),
        }
    report = {"video_dir": str(root), "missing_prompts": missing, "frames": [min(lengths), max(lengths)], "horizons": table}
    (root / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
