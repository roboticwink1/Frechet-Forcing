"""Paper-protocol judges that the short PSNR/FVD harness does not cover.

Holdout CLIP-FD embeds every 8th frame with CLIP ViT-B/16. Brightness is mean
Rec.601 luma over ground truth. Chunk-boundary flicker is the 16x16-block luma
change across a chunk seam divided by the change inside a latent, then the
geometric mean over clips. DROID command-following replays each episode
forwards and backwards (see ``miniworld.data.droid.replay_indices``) and scores
PSNR in the same horizon bins. Sekai command-following forks a left and a right
yaw at fixed frames and scores the sign and the size of the resulting turn.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from miniworld.conditioning.poses import mat_to_pose, pose_to_mat

LUMA = (0.299, 0.587, 0.114)
CHUNK_RGB = 8
LATENT_RGB = 4
EMBED_STRIDE = 8
DROID_REF_STRIDE = 2

# Latent edges of the published bins. RGB ends are frame_of_latent:
# 1, 253, 509, 1021, 1789, 2997, 4001.
PAPER_LATENT_BINS = (1, 64, 128, 256, 448, 750, 1001)
PAPER_BIN_SPEC = "1,64,128,256,448,750,1001"

DROID_LATENTS = 1024  # 4093 RGB frames
SEKAI_GT_LATENTS = 448  # 1789 RGB frames of the recorded trajectory
SEKAI_LATENTS = 1001  # 4001 RGB frames
# frame_of_latent(224) == 893, frame_of_latent(896) == 3581.
TURN_PREFIXES = (224, 896)
TURN_LATENTS = 12
TURN_DEG_PER_FRAME = 0.75  # left-minus-right command is 70.5 degrees

MOVES = re.compile(r"\b(put|place|move|pick|take|remove|transfer|stack|lift|grab|set)\b", re.I)
IRREVERSIBLE = re.compile(
    r"\b(pour|wipe|fold|unfold|open|close|shut|push|pull|turn|press|stir|clean|wash|flip|rotate|scoop|"
    r"hang|draw|write|cut|plug|unplug|insert|zip|spread|shake|knock|drop|throw|roll|slide|squeeze|"
    r"tear|crumple|cover|uncover|wrap|unwrap|empty|fill|tilt|twist|screw|unscrew|button|switch|"
    r"use|using|substance|some of|water|liquid|towel|cloth|fabric|shirt|paper|bag|rope|string|cable)\b",
    re.I,
)

DROID_COLUMNS = (
    "psnr", "clip_cos", "clip_fd", "real_clip_fd", "fvd", "sharp", "luma",
    "luma_half", "flick_chunk", "real_flick_chunk",
)
SEKAI_COLUMNS = (
    "clip_fd", "real_clip_fd", "fvd", "sharp", "luma", "luma_half", "flick_chunk",
    "real_flick_chunk", "psnr", "yaw_corr", "yaw_err",
)


def rgb_len(n_latents: int) -> int:
    """RGB frames produced by ``n_latents`` WAN latents (1 + 4 per later latent)."""
    return 4 * (int(n_latents) - 1) + 1


def frame_of_latent(j: int) -> int:
    """First RGB index owned by latent ``j`` (latent 0 owns frame 0)."""
    return max(0, 4 * int(j) - 3)


def parse_latent_bins(spec: str) -> List[int]:
    """Strictly increasing latent edges. Pairs of neighbours are the bins."""
    edges = [int(part) for part in str(spec).split(",") if part.strip()]
    if len(edges) < 2:
        raise ValueError(f"need at least two latent bin edges, got {spec!r}")
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"latent bin edges must increase, got {edges}")
    return edges


def count_reversals(frame_index: np.ndarray) -> int:
    """Direction changes in a ping-pong frame index, excluding the start."""
    delta = np.diff(np.asarray(frame_index, dtype=np.int64))
    signs = np.sign(delta)
    signs = signs[signs != 0]
    if signs.size < 2:
        return 0
    return int(np.sum(signs[1:] * signs[:-1] < 0))


def task_is_reversible(text: str) -> bool:
    """True when the instruction moves an object and names nothing irreversible."""
    return bool(MOVES.search(text)) and not IRREVERSIBLE.search(text)


def select_reversible_episodes(
    root: str,
    *,
    episode_from: int = 55000,
    min_len: int = 240,
    max_len: int = 600,
    clips: int = 32,
    episodes: str = "",
) -> List[Dict[str, object]]:
    """Evenly spaced held-out DROID episodes eligible for reversal replay."""
    import json

    wanted = {int(part) for part in episodes.split(",") if part.strip()} if episodes else None
    rows: List[Dict[str, object]] = []
    path = Path(root) / "meta" / "episodes.jsonl"
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            episode = int(record["episode_index"])
            length = int(record["length"])
            tasks = [task for task in record.get("tasks", []) if task]
            if wanted is not None:
                if episode in wanted:
                    rows.append({"episode": episode, "length": length, "task": tasks[0] if tasks else ""})
                continue
            if episode < episode_from or not (min_len <= length <= max_len) or not tasks:
                continue
            text = " ".join(tasks)
            if task_is_reversible(text):
                rows.append({"episode": episode, "length": length, "task": tasks[0]})
    if wanted is not None or not rows:
        return rows
    picks = np.unique(np.round(np.linspace(0, len(rows) - 1, int(clips))).astype(int))
    return [rows[int(i)] for i in picks]


def luma_series(frames_01: torch.Tensor) -> torch.Tensor:
    """Per-frame mean Rec.601 luma of ``(T, 3, H, W)`` in ``[0, 1]``."""
    weight = frames_01.new_tensor(LUMA).view(1, 3, 1, 1)
    return (frames_01.float() * weight).sum(1).mean((1, 2))


def laplacian_energy(frames_01: torch.Tensor) -> torch.Tensor:
    """Mean squared Laplacian of luma, one value per frame."""
    luma = (
        0.299 * frames_01[:, 0] + 0.587 * frames_01[:, 1] + 0.114 * frames_01[:, 2]
    ).unsqueeze(1)
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=luma.dtype,
        device=luma.device,
    ).view(1, 1, 3, 3)
    return F.conv2d(luma, kernel).pow(2).mean(dim=(1, 2, 3))


def block_change(frames_01: torch.Tensor) -> torch.Tensor:
    """Mean absolute 16x16-block luma change between consecutive frames, ``(T-1,)``.

    Pair ``f -> f+1`` crosses a latent boundary when ``f % 4 == 0`` (latent 0 is
    frame 0, then four frames per latent) and a chunk boundary when ``f % 8 == 4``
    (two latents per chunk).
    """
    if frames_01.shape[-1] < 16 or frames_01.shape[-2] < 16:
        raise ValueError(
            f"chunk-boundary flicker needs at least 16x16 frames, got {tuple(frames_01.shape[-2:])}"
        )
    weight = frames_01.new_tensor(LUMA).view(1, 3, 1, 1)
    luma = (frames_01.float() * weight).sum(1, keepdim=True)
    pooled = F.avg_pool2d(luma, 16)
    return (pooled[1:] - pooled[:-1]).abs().mean((1, 2, 3)).cpu()


def flicker_stats(
    changes: Sequence[torch.Tensor],
    f_lo: int,
    f_hi: int,
    prefix: str = "",
    *,
    chunk_rgb: int = CHUNK_RGB,
) -> Dict[str, float]:
    """Geometric mean over clips of (chunk-boundary change / inside-latent change).

    1 means the seam is no larger than the change inside a latent. Pairs are
    those whose source frame lies in ``[f_lo, f_hi)``.
    """
    logs: List[float] = []
    for change in changes:
        frame = torch.arange(change.shape[0])
        selected = (frame >= f_lo) & (frame < min(f_hi, change.shape[0]))
        seam = selected & (frame % chunk_rgb == chunk_rgb // 2)
        inside = selected & (frame % LATENT_RGB != 0)
        if bool(seam.any()) and bool(inside.any()):
            ratio = change[seam].mean().clamp_min(1e-6) / change[inside].mean().clamp_min(1e-6)
            logs.append(math.log(float(ratio)))
    if not logs:
        return {}
    return {f"{prefix}flick_chunk": math.exp(sum(logs) / len(logs))}


def frechet_between(left: torch.Tensor, right: torch.Tensor) -> float:
    """Full-covariance Fréchet distance between two feature clouds."""
    from miniworld.eval.fvd import compute_fvd

    if left.ndim != 2 or right.ndim != 2 or left.shape[0] < 2 or right.shape[0] < 2:
        return float("nan")
    return compute_fvd(right.detach().double().cpu().numpy(), left.detach().double().cpu().numpy())


def frechet_to_ref(feats: torch.Tensor, mu, sigma) -> float:
    """Fréchet distance from ``feats`` to a fixed Gaussian, as on Sekai."""
    from miniworld.posttrain.fd_loss import frechet_distance, psd_sqrt

    samples = feats.detach().double().cpu()
    if samples.ndim != 2 or samples.shape[0] < 2:
        return float("nan")
    mu_ref = torch.as_tensor(mu, dtype=torch.float64).cpu()
    sigma_ref = torch.as_tensor(sigma, dtype=torch.float64).cpu()
    return float(frechet_distance(
        samples.mean(0), torch.cov(samples.T), mu_ref, sigma_ref, psd_sqrt(sigma_ref),
    ))


def _unit(feats: torch.Tensor) -> torch.Tensor:
    return F.normalize(feats.float(), dim=-1)


def _clip_slice(feats: torch.Tensor, index: Optional[torch.Tensor], f_lo: int, f_hi: int, stride: int) -> torch.Tensor:
    if index is None:
        lo, hi = math.ceil(f_lo / stride), math.ceil(f_hi / stride)
        return feats[lo:hi]
    keep = (index >= f_lo) & (index < f_hi)
    return feats[keep]


def _mean_ratio(pred: Sequence[torch.Tensor], gt: Sequence[torch.Tensor]) -> float:
    return float(torch.cat(list(pred)).mean() / torch.cat(list(gt)).mean().clamp_min(1e-8))


def _luma_half(rows: Sequence[dict], key_pred: str, key_gt: str, f_lo: int, f_hi: int) -> float:
    ratios: List[float] = []
    for row in rows:
        pred = row[key_pred]
        if pred.shape[0] <= f_lo:
            continue
        piece = pred[f_lo:min(f_hi, pred.shape[0])]
        if piece.numel() == 0:
            continue
        denom = row[key_gt].mean().clamp_min(1e-6)
        ratios.append(float(piece.mean() / denom))
    if not ratios:
        return float("nan")
    return float(np.mean([ratio >= 0.5 for ratio in ratios]))


def _available(rows: Sequence[dict], key: str, f_lo: int, f_hi: int) -> List[torch.Tensor]:
    parts = []
    for row in rows:
        series = row[key]
        if series.shape[0] <= f_lo:
            continue
        piece = series[f_lo:min(f_hi, series.shape[0])]
        if piece.numel():
            parts.append(piece)
    return parts


def summarise_droid(rows: Sequence[dict], bins: Sequence[int], stride: int = EMBED_STRIDE) -> Dict[str, Dict[str, float]]:
    """DROID horizon table: PSNR, CLIP-FD against the 32 episodes, FVD, luma, flicker."""
    out: Dict[str, Dict[str, float]] = {}
    reference = torch.cat([row["clip_ref"] for row in rows]) if rows and "clip_ref" in rows[0] else None
    for lo, hi in zip(bins[:-1], bins[1:]):
        f_lo, f_hi = frame_of_latent(lo), frame_of_latent(hi)
        bucket: Dict[str, float] = {"frames": f"{f_lo}-{f_hi}"}
        psnr = _available(rows, "psnr", f_lo, f_hi)
        if psnr:
            bucket["psnr"] = float(torch.cat(psnr).mean())
        if reference is not None and "clip_pred" in rows[0]:
            pred = torch.cat([_clip_slice(row["clip_pred"], row.get("clip_idx_pred"), f_lo, f_hi, stride) for row in rows])
            gt = torch.cat([_clip_slice(row["clip_gt"], row.get("clip_idx_gt"), f_lo, f_hi, stride) for row in rows])
            if pred.numel() and gt.numel():
                paired = [
                    (_unit(a), _unit(b))
                    for a, b in (
                        (_clip_slice(row["clip_pred"], row.get("clip_idx_pred"), f_lo, f_hi, stride),
                         _clip_slice(row["clip_gt"], row.get("clip_idx_gt"), f_lo, f_hi, stride))
                        for row in rows
                    )
                    if a.numel() and b.numel()
                ]
                if paired:
                    bucket["clip_cos"] = float(torch.cat([(a[:len(b)] * b[:len(a)]).sum(-1) for a, b in paired]).mean())
            bucket["clip_fd"] = frechet_between(pred, reference)
            bucket["real_clip_fd"] = frechet_between(gt, reference)
        if "i3d" in rows[0]:
            w_lo, w_hi = f_lo // 16, max(f_lo // 16 + 1, f_hi // 16)
            generated = torch.cat([row["i3d"][w_lo:w_hi] for row in rows])
            real = torch.cat([row["i3d_gt"][w_lo:w_hi] for row in rows])
            bucket["fvd"] = frechet_between(generated, real)
        lap_p, lap_g = _available(rows, "lap", f_lo, f_hi), _available(rows, "lap_gt", f_lo, f_hi)
        if lap_p and lap_g:
            bucket["sharp"] = _mean_ratio(lap_p, lap_g)
        luma_p, luma_g = _available(rows, "luma", f_lo, f_hi), _available(rows, "luma_gt", f_lo, f_hi)
        if luma_p and luma_g:
            bucket["luma"] = _mean_ratio(luma_p, luma_g)
            bucket["luma_half"] = _luma_half(rows, "luma", "luma_gt", f_lo, f_hi)
        if "block" in rows[0]:
            bucket.update(flicker_stats([row["block"] for row in rows], f_lo, f_hi))
            bucket.update(flicker_stats([row["block_gt"] for row in rows], f_lo, f_hi, prefix="real_"))
        out[f"L{lo:04d}-{hi:04d}"] = bucket
    reversals = [int(row["n_reversals"]) for row in rows if "n_reversals" in row]
    meta: Dict[str, float] = {"clips": float(len(rows))}
    if reversals:
        meta["reversals_median"] = float(np.median(reversals))
        meta["reversals_min"] = float(min(reversals))
        meta["reversals_max"] = float(max(reversals))
    if rows and "vae_psnr" in rows[0]:
        meta["vae_psnr"] = float(np.mean([row["vae_psnr"] for row in rows]))
    out["meta"] = meta
    return out


def follow_stats(rows: Sequence[dict], starts: Sequence[int], f_lo: int, f_hi: int, key: str) -> Dict[str, float]:
    """Yaw correlation, yaw error, and translation cosine for windows starting in the bin."""
    measured, commanded_yaw, direction = [], [], []
    for row in rows:
        series = row.get(key)
        if not series:
            continue
        for i, start in enumerate(starts):
            if not (f_lo <= start < f_hi) or i >= len(series) or i >= len(row["cmd"]):
                continue
            yaw, trans = series[i]
            cmd_yaw, cmd_trans, magnitude = row["cmd"][i]
            measured.append(yaw)
            commanded_yaw.append(cmd_yaw)
            if magnitude > 1e-3:
                direction.append(float(torch.as_tensor(trans).float().dot(torch.as_tensor(cmd_trans).float())))
    if len(measured) < 3:
        return {}
    measured_a = np.asarray(measured, dtype=np.float64)
    commanded_a = np.asarray(commanded_yaw, dtype=np.float64)
    centered = commanded_a - commanded_a.mean()
    out = {
        "yaw_gain": float((centered * (measured_a - measured_a.mean())).sum() / max(float((centered ** 2).sum()), 1e-9)),
        "yaw_err": float(np.abs(measured_a - commanded_a).mean()),
        "yaw_corr": (
            float(np.corrcoef(measured_a, commanded_a)[0, 1])
            if measured_a.std() > 1e-6 and commanded_a.std() > 1e-6
            else float("nan")
        ),
    }
    if direction:
        out["dir_cos"] = float(np.mean(direction))
    return out


def score_turns(rows: Sequence[dict], prefix: int) -> Dict[str, float]:
    """Paired left-vs-right turn accuracy at one fork.

    ``turn_acc`` is the fraction of clips whose left branch yaws to the commanded
    side of the right branch. ``branch_acc`` scores each branch on its own.
    ``turn_gain`` is the measured left-right gap over the commanded gap (70.5
    degrees at the paper setting).
    """
    measured, commanded_gap, branch_hits = [], [], []
    for row in rows:
        left_yaw, left_cmd = row["turns"][(prefix, "L")]
        right_yaw, right_cmd = row["turns"][(prefix, "R")]
        measured.append(left_yaw - right_yaw)
        commanded_gap.append(left_cmd - right_cmd)
        for yaw, cmd in ((left_yaw, left_cmd), (right_yaw, right_cmd)):
            branch_hits.append(float(np.sign(yaw) == np.sign(cmd) and np.sign(cmd) != 0))
    measured_a = np.asarray(measured, dtype=np.float64)
    commanded_a = np.asarray(commanded_gap, dtype=np.float64)
    gain = float(measured_a.mean() / commanded_a.mean()) if abs(float(commanded_a.mean())) > 1e-8 else float("nan")
    return {
        "turn_acc": float(np.mean(np.sign(measured_a) == np.sign(commanded_a))),
        "turn_acc_pct": float(100.0 * np.mean(np.sign(measured_a) == np.sign(commanded_a))),
        "branch_acc": float(np.mean(branch_hits)) if branch_hits else float("nan"),
        "turn_gain": gain,
        "turn_cmd_deg": float(commanded_a.mean()),
        "n": float(len(rows)),
    }


def summarise_sekai(
    rows: Sequence[dict],
    bins: Sequence[int],
    gt_latents: int,
    refs: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    starts: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """Sekai horizon table. CLIP-FD uses the training Gaussian in ``refs``."""
    out: Dict[str, Dict[str, float]] = {}
    refs = refs or {}
    starts = list(starts or [])
    real_i3d = torch.cat([row["i3d_real"] for row in rows]) if rows and "i3d_real" in rows[0] else None
    for lo, hi in zip(bins[:-1], bins[1:]):
        f_lo, f_hi = frame_of_latent(lo), frame_of_latent(hi)
        bucket: Dict[str, float] = {"frames": f"{f_lo}-{f_hi}"}
        for name, (mu, sigma) in refs.items():
            pred_key = f"{name}_pred"
            if pred_key not in rows[0]:
                continue
            pred = torch.cat([
                _clip_slice(row[pred_key], row.get(f"{name}_idx_pred"), f_lo, f_hi, EMBED_STRIDE) for row in rows
            ])
            if pred.shape[0] > 2:
                bucket[f"{name}_fd"] = frechet_to_ref(pred, mu, sigma)
            gt_key = f"{name}_real"
            if hi <= gt_latents and gt_key in rows[0]:
                gt = torch.cat([
                    _clip_slice(row[gt_key], row.get(f"{name}_idx"), f_lo, f_hi, EMBED_STRIDE) for row in rows
                ])
                if gt.shape[0] > 2:
                    bucket[f"real_{name}_fd"] = frechet_to_ref(gt, mu, sigma)
        if "clip_pred" in rows[0] and hi <= gt_latents and "clip_real" in rows[0]:
            paired = []
            for row in rows:
                pred = _unit(_clip_slice(row["clip_pred"], row.get("clip_idx_pred"), f_lo, f_hi, EMBED_STRIDE))
                gt = _unit(_clip_slice(row["clip_real"], row.get("clip_idx"), f_lo, f_hi, EMBED_STRIDE))
                if pred.numel() and gt.numel():
                    paired.append((pred[:len(gt)] * gt[:len(pred)]).sum(-1))
            if paired:
                bucket["clip_cos"] = float(torch.cat(paired).mean())
        if real_i3d is not None:
            w_lo, w_hi = f_lo // 16, max(f_lo // 16 + 1, f_hi // 16)
            generated = torch.cat([row["i3d"][w_lo:w_hi] for row in rows])
            bucket["fvd"] = frechet_between(generated, real_i3d)
            bucket["fvd_n"] = float(generated.shape[0])
        lap = _available(rows, "lap", f_lo, f_hi)
        if lap and "lap_real" in rows[0]:
            bucket["sharp"] = float(torch.cat(lap).mean() / torch.cat([row["lap_real"] for row in rows]).mean().clamp_min(1e-8))
        luma = _available(rows, "luma", f_lo, f_hi)
        if luma and "luma_real" in rows[0]:
            bucket["luma"] = float(torch.cat(luma).mean() / torch.cat([row["luma_real"] for row in rows]).mean().clamp_min(1e-8))
            bucket["luma_half"] = _luma_half(rows, "luma", "luma_real", f_lo, f_hi)
        if "block" in rows[0]:
            bucket.update(flicker_stats([row["block"] for row in rows], f_lo, f_hi))
            if hi <= gt_latents and "block_real" in rows[0]:
                bucket.update(flicker_stats([row["block_real"] for row in rows], f_lo, f_hi, prefix="real_"))
        if hi <= gt_latents and "psnr" in rows[0]:
            psnr = _available(rows, "psnr", f_lo, f_hi)
            if psnr:
                bucket["psnr"] = float(torch.cat(psnr).mean())
        if starts and "follow_pred" in rows[0]:
            bucket.update(follow_stats(rows, starts, f_lo, f_hi, "follow_pred"))
            if hi <= gt_latents and "follow_real" in rows[0]:
                for name, value in follow_stats(rows, starts, f_lo, f_hi, "follow_real").items():
                    bucket[f"real_{name}"] = value
        out[f"L{lo:04d}-{hi:04d}"] = bucket
    if rows and "turns" in rows[0]:
        for prefix in sorted({key[0] for key in rows[0]["turns"]}):
            out[f"turn@{prefix}"] = score_turns(rows, prefix)
            out[f"turn@{prefix}"]["frame"] = float(frame_of_latent(prefix))
    out["meta"] = {"clips": float(len(rows)), "gt_latents": float(gt_latents)}
    return out


def summarise_aligned(
    rows: Sequence[dict],
    bins: Sequence[int],
    *,
    stride: int = EMBED_STRIDE,
    ref: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Dict[str, float]]:
    """Brightness, flicker, and holdout CLIP-FD for time-aligned pred/GT clips.

    Without ``ref``, the reference cloud is every embedded GT frame of the
    evaluated clips. With ``ref``, distances use that fixed Gaussian and the
    GT frames in the bin supply the floor.
    """
    out: Dict[str, Dict[str, float]] = {}
    bank = None if ref is not None or not rows or "clip_real" not in rows[0] else torch.cat([row["clip_real"] for row in rows])
    for lo, hi in zip(bins[:-1], bins[1:]):
        f_lo, f_hi = frame_of_latent(lo), frame_of_latent(hi)
        if not rows or not any(row["luma"].shape[0] > f_lo for row in rows):
            continue
        bucket: Dict[str, float] = {"frames": f"{f_lo}-{f_hi}"}
        psnr = _available(rows, "psnr", f_lo, f_hi)
        if psnr:
            bucket["psnr"] = float(torch.cat(psnr).mean())
        lap_p, lap_g = _available(rows, "lap", f_lo, f_hi), _available(rows, "lap_gt", f_lo, f_hi)
        if lap_p and lap_g:
            bucket["sharp"] = _mean_ratio(lap_p, lap_g)
        luma_p, luma_g = _available(rows, "luma", f_lo, f_hi), _available(rows, "luma_gt", f_lo, f_hi)
        if luma_p and luma_g:
            bucket["luma"] = _mean_ratio(luma_p, luma_g)
            bucket["luma_half"] = _luma_half(rows, "luma", "luma_gt", f_lo, f_hi)
        if "block" in rows[0]:
            bucket.update(flicker_stats([row["block"] for row in rows], f_lo, f_hi))
            if "block_gt" in rows[0]:
                bucket.update(flicker_stats([row["block_gt"] for row in rows], f_lo, f_hi, prefix="real_"))
        if "clip_pred" in rows[0]:
            pred = torch.cat([
                _clip_slice(row["clip_pred"], row.get("clip_idx_pred"), f_lo, f_hi, stride) for row in rows
            ])
            gt = torch.cat([
                _clip_slice(row["clip_real"], row.get("clip_idx"), f_lo, f_hi, stride) for row in rows
            ]) if "clip_real" in rows[0] else None
            if ref is not None:
                bucket["clip_fd"] = frechet_to_ref(pred, ref[0], ref[1])
                if gt is not None:
                    bucket["real_clip_fd"] = frechet_to_ref(gt, ref[0], ref[1])
            elif bank is not None:
                bucket["clip_fd"] = frechet_between(pred, bank)
                if gt is not None:
                    bucket["real_clip_fd"] = frechet_between(gt, bank)
        out[f"L{lo:04d}-{hi:04d}"] = bucket
    out["meta"] = {"clips": float(len(rows))}
    return out


def turn_poses(base: torch.Tensor, start: int, frames: int, deg: float) -> torch.Tensor:
    """``base[:start]`` followed by ``frames`` of constant-rate yaw at the clip's walking speed."""
    intrinsics, extrinsics = pose_to_mat(base[:start].double())
    if start > 1:
        speed = (extrinsics[1:, :3, 3] - extrinsics[:-1, :3, 3]).norm(dim=1).median()
    else:
        speed = extrinsics.new_zeros(())
    theta = math.radians(deg)
    step = torch.eye(4, dtype=torch.float64)
    step[0, 0] = step[2, 2] = math.cos(theta)
    step[0, 2] = math.sin(theta)
    step[2, 0] = -math.sin(theta)
    step[2, 3] = -float(speed)
    current = extrinsics[-1]
    extra = []
    for _ in range(frames):
        current = step @ current
        extra.append(current)
    full = torch.cat([extrinsics, torch.stack(extra)])
    cameras = torch.cat([intrinsics, intrinsics[-1:].expand(frames, -1)])
    return mat_to_pose(cameras, full).float()


def rel_motion(pose_a: torch.Tensor, pose_b: torch.Tensor):
    """Yaw in degrees, unit translation, and translation length of camera b relative to a."""
    rotation = pose_b[:3, :3] @ pose_a[:3, :3].T
    translation = pose_b[:3, 3] - rotation @ pose_a[:3, 3]
    yaw = math.degrees(math.atan2(float(rotation[0, 2]), float(rotation[2, 2])))
    length = translation.norm().clamp_min(1e-8)
    return yaw, translation / length, float(length)


def commanded(poses: torch.Tensor, starts: Sequence[int], span: int):
    """Commanded ``(yaw_deg, unit_translation, translation_norm)`` of each window."""
    _, extrinsics = pose_to_mat(poses.double())
    result = []
    for start in starts:
        end = min(int(start) + int(span), extrinsics.shape[0] - 1)
        yaw, direction, magnitude = rel_motion(extrinsics[int(start)], extrinsics[end])
        result.append((yaw, direction, magnitude))
    return result


@torch.no_grad()
def embed_strided(net, frames_01: torch.Tensor, stride: int = EMBED_STRIDE, batch: int = 64):
    """CLIP (or other ViT) features of every ``stride``-th ``(T, 3, H, W)`` frame, plus indices."""
    model, mean, std, hw = net
    width = int(getattr(model, "num_features", 0))
    if frames_01.shape[0] == 0:
        return torch.empty(0, width), torch.empty(0, dtype=torch.long)
    device = next(model.parameters()).device
    index = torch.arange(0, frames_01.shape[0], int(stride))
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pieces = []
    for start in range(0, len(index), batch):
        image = frames_01[index[start:start + batch]].to(device, dtype=torch.float32)
        image = (F.interpolate(image, size=hw, mode="bilinear", antialias=True) - mean_t) / std_t
        if hasattr(model, "forward_features"):
            features = model.forward_features(image)[:, 0]
        else:
            features = model(image)
        pieces.append(features.float().cpu())
    return torch.cat(pieces), index


@torch.no_grad()
def i3d_window_features(detector, frames_01: torch.Tensor, window: int = 16, batch_size: int = 8) -> torch.Tensor:
    """Non-overlapping I3D features with the StyleGAN-V rescale/resize preprocessing."""
    count = max(0, (frames_01.shape[0] - window) // window + 1)
    if count == 0:
        return torch.empty(0, 400)
    clips = torch.stack([frames_01[i * window:(i + 1) * window] for i in range(count)])
    clips = clips.permute(0, 2, 1, 3, 4).contiguous()
    device = next(detector.parameters()).device
    pieces = []
    for start in range(0, count, batch_size):
        batch = clips[start:start + batch_size].to(device).float() * 255.0
        pieces.append(detector(batch, rescale=True, resize=True, return_features=True).float().cpu())
    return torch.cat(pieces)


@torch.no_grad()
def decode_latents_01(vae, latents: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Stream-decode ``(1, C, T, H, W)`` latents to ``(T, 3, H, W)`` in ``[0, 1]``."""
    from miniworld.vae.codec import StreamingVAEDecoder

    decoder = StreamingVAEDecoder(vae)
    decoder.begin()
    pieces = []
    try:
        for start in range(0, latents.shape[2], chunk):
            rgb = decoder.step(latents[:1, :, start:start + chunk].float())[0]
            pieces.append(((rgb.float().clamp(-1, 1) + 1) * 0.5).permute(1, 0, 2, 3))
    finally:
        decoder.end()
    return torch.cat(pieces)


def aligned_row(pred_01: torch.Tensor, gt_01: torch.Tensor, *, clip_net=None, stride: int = EMBED_STRIDE) -> dict:
    """Per-clip series consumed by :func:`summarise_aligned`."""
    from miniworld.eval.metrics import compute_psnr_series

    length = min(pred_01.shape[0], gt_01.shape[0])
    pred, gt = pred_01[:length], gt_01[:length]
    row = {
        "psnr": compute_psnr_series(pred, gt).cpu(),
        "luma": luma_series(pred).cpu(),
        "luma_gt": luma_series(gt).cpu(),
        "lap": laplacian_energy(pred).cpu(),
        "lap_gt": laplacian_energy(gt).cpu(),
        "block": block_change(pred),
        "block_gt": block_change(gt),
    }
    if clip_net is not None:
        row["clip_pred"], row["clip_idx_pred"] = embed_strided(clip_net, pred, stride)
        row["clip_real"], row["clip_idx"] = embed_strided(clip_net, gt, stride)
    return row


def format_summary(name: str, results: Dict[str, Dict[str, float]], columns: Iterable[str]) -> str:
    """Text table of one checkpoint's horizon bins and turn forks."""
    lines = [f"=== {name}  clips={results.get('meta', {}).get('clips', 0)}"]
    header = f"{'bin':<16}" + "".join(f"{col:>14}" for col in columns)
    lines.append(header)
    for key, bucket in results.items():
        if not key.startswith("L"):
            continue
        cells = []
        for col in columns:
            value = bucket.get(col, float("nan"))
            cells.append(f"{value:14.3f}" if isinstance(value, float) else f"{'':>14}")
        lines.append(f"{key:<16}" + "".join(cells))
    for key, bucket in results.items():
        if key.startswith("turn@"):
            lines.append(
                f"{key:<16} frame={bucket.get('frame', float('nan')):.0f} "
                f"acc={bucket['turn_acc'] * 100:.1f}% "
                f"branch={bucket.get('branch_acc', float('nan')) * 100:.1f}% "
                f"gain={bucket['turn_gain'] * 100:.1f}% "
                f"cmd={bucket['turn_cmd_deg']:.1f}deg"
            )
    meta = results.get("meta", {})
    if "reversals_median" in meta:
        lines.append(
            f"reversals median={meta['reversals_median']:.0f} "
            f"range={meta['reversals_min']:.0f}-{meta['reversals_max']:.0f}"
        )
    return "\n".join(lines)
