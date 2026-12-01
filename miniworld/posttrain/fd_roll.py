"""Rollout-based Fréchet matching in latent space (L_ctx) and perceptual space (L_real)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

from miniworld.posttrain.fd_loss import FDJudge, fd_loss, judge_frames, world_size
from miniworld.posttrain.latent_fd import LatentFDJudge, latent_fd_loss
from miniworld.posttrain.staircase_rollout import staircase_rollout


@dataclass
class FDRollConfig:
    """Horizon and gradient extent for pixel-space Fréchet matching."""

    self_chunks: int = 40
    grad_chunks: int = 2
    decode_chunks: int = 2
    frame_stride: int = 2
    history_len: int = 1
    num_steps: int = 8
    ar_step: int = 1
    inflight_chunks: int = 8
    max_cache_chunks: int = 24
    sink_frames: int = 1
    decode_checkpoint: bool = True


def decode_for_features(
    vae, latents: torch.Tensor, chunk: int, frame_stride: int, checkpoint: bool = True
) -> torch.Tensor:
    """Differentiably decode latents to ``(N, 3, H, W)`` frames in ``[0, 1]``."""
    if checkpoint:
        rgb = torch.utils.checkpoint.checkpoint(vae.decode, latents, use_reentrant=False)
    else:
        rgb = vae.decode(latents)
    frames = ((rgb[0].permute(1, 0, 2, 3).float() + 1.0) * 0.5).clamp(0, 1)
    drop = min(chunk * 4, max(frames.shape[0] - 1, 0))
    return frames[drop:][::frame_stride]


@torch.no_grad()
def warm_start_moments(
    student,
    vae,
    judges: Sequence[FDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: FDRollConfig,
    *,
    decode_chunks: int = 20,
) -> int:
    """Seed running perceptual moments from no-grad student rollouts."""
    _reject_centred(judges)
    chunk = int(student.df_chunk_size)
    frames = min(int(cfg.self_chunks) * chunk, latents.shape[2])
    frames = (frames // chunk) * chunk
    out = staircase_rollout(
        student,
        latents,
        cond_seq,
        total_len=frames,
        history_len=int(cfg.history_len),
        num_steps=int(cfg.num_steps),
        ar_step=int(cfg.ar_step),
        inflight_chunks=int(cfg.inflight_chunks),
        max_cache_chunks=int(cfg.max_cache_chunks),
        sink_frames=int(cfg.sink_frames),
        grad_outer_steps=0,
    )
    span = (int(decode_chunks) + 1) * chunk
    tail = out.latents[:, :, max(frames - span, 0) : frames]
    pixels = decode_for_features(vae, tail, chunk, 1, checkpoint=False)
    for judge in judges:
        judge.ema.warm_start(judge.features(judge_frames(judge, pixels, int(cfg.frame_stride))))
    return int(pixels[:: int(cfg.frame_stride)].shape[0])


@dataclass
class LatentRollConfig:
    """Horizon and gradient extent for latent-space and hybrid Fréchet matching."""

    self_chunks: int = 40
    grad_chunks: int = 2
    history_len: int = 1
    num_steps: int = 8
    ar_step: int = 1
    inflight_chunks: int = 8
    max_cache_chunks: int = 24
    sink_frames: int = 1
    score_chunks: int = 0


def _rollout(student, latents, cond_seq, cfg: LatentRollConfig, grad_chunks: int, noise=None):
    chunk = int(student.df_chunk_size)
    frames = min(int(cfg.self_chunks) * chunk, latents.shape[2])
    frames = (frames // chunk) * chunk
    if frames < chunk * 2:
        raise ValueError(f"need at least two chunks, got self_chunks={cfg.self_chunks}")
    out = staircase_rollout(
        student,
        latents,
        cond_seq,
        total_len=frames,
        history_len=int(cfg.history_len),
        num_steps=int(cfg.num_steps),
        ar_step=int(cfg.ar_step),
        inflight_chunks=int(cfg.inflight_chunks),
        max_cache_chunks=int(cfg.max_cache_chunks),
        sink_frames=int(cfg.sink_frames),
        grad_outer_steps=grad_chunks,
        noise=noise,
    )
    scored = out.latents[:, :, :frames]
    graded_from = int(out.grad_slice.start)
    start = 0
    if int(cfg.score_chunks) > 0:
        span = int(cfg.score_chunks) * chunk
        start = max(frames - span, 0)
        scored = scored[:, :, start:]
        graded_from -= start
    truth = latents[:, :, start:frames].detach()
    return scored, frames, graded_from, truth


@torch.no_grad()
def warm_start_latent_moments(
    student,
    judges: Sequence[LatentFDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: LatentRollConfig,
) -> int:
    """Seed running latent moments from no-grad student rollouts."""
    scored, _, _, truth = _rollout(student, latents, cond_seq, cfg, grad_chunks=0)
    count = 0
    for judge in judges:
        feats = judge.features(scored, centre_on=truth)
        judge.ema.warm_start(feats)
        count = int(feats.shape[0]) * world_size()
    return count


def latent_roll_loss(
    student,
    judges: Sequence[LatentFDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: LatentRollConfig,
    *,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Latent-space Fréchet Distance on a free-running staircase rollout."""
    scored, frames, graded_from, truth = _rollout(
        student, latents, cond_seq, cfg, grad_chunks=int(cfg.grad_chunks), noise=noise
    )
    loss, logs = latent_fd_loss(judges, scored, graded_from=graded_from, centre_on=truth)
    logs["fd_graded_from"] = float(graded_from)
    logs["fd_latents"] = float(scored.shape[2])
    logs["fd_rollout_frames"] = float(frames)
    return loss, logs


def _decoded_tail(vae, scored: torch.Tensor, chunk: int, decode_chunks: int, checkpoint: bool):
    span = (int(decode_chunks) + 1) * chunk
    if span > scored.shape[2]:
        raise ValueError(
            f"decoding {span} latents but only {scored.shape[2]} are scored; "
            "raise score_chunks or lower decode_chunks"
        )
    return decode_for_features(vae, scored[:, :, -span:], chunk, 1, checkpoint=checkpoint)


def _decoded_truth(vae, truth: torch.Tensor, judges: Sequence[FDJudge], chunk: int, decode_chunks: int):
    if not any(j.centred for j in judges):
        return None
    if truth.shape[0] != 1:
        raise ValueError("clip-centred pixel judges decode one clip per rank; use batch_size 1")
    with torch.no_grad():
        return _decoded_tail(vae, truth, chunk, decode_chunks, checkpoint=False)


def _reject_centred(judges: Sequence[FDJudge]) -> None:
    if any(j.centred for j in judges):
        raise ValueError(
            "clip-centred pixel judges need the hybrid rollout; also pass --latent_fd_stats"
        )


@torch.no_grad()
def warm_start_hybrid_moments(
    student,
    vae,
    latent_judges: Sequence[LatentFDJudge],
    pixel_judges: Sequence[FDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: LatentRollConfig,
    *,
    decode_chunks: int,
    frame_stride: int,
) -> Tuple[int, int]:
    """Seed both latent and perceptual moments from one no-grad rollout."""
    chunk = int(student.df_chunk_size)
    scored, _, _, truth = _rollout(student, latents, cond_seq, cfg, grad_chunks=0)
    windows = 0
    for judge in latent_judges:
        feats = judge.features(scored, centre_on=truth)
        judge.ema.warm_start(feats)
        windows = int(feats.shape[0]) * world_size()
    pixels = _decoded_tail(vae, scored, chunk, decode_chunks, checkpoint=False)
    gt = _decoded_truth(vae, truth, pixel_judges, chunk, decode_chunks)
    for judge in pixel_judges:
        centre = judge_frames(judge, gt, frame_stride) if judge.centred else None
        judge.ema.warm_start(judge.scored_features(judge_frames(judge, pixels, frame_stride), centre))
    return windows, int(pixels[:: int(frame_stride)].shape[0]) * world_size()


def hybrid_roll_loss(
    student,
    vae,
    latent_judges: Sequence[LatentFDJudge],
    pixel_judges: Sequence[FDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: LatentRollConfig,
    *,
    decode_chunks: int,
    frame_stride: int,
    decode_checkpoint: bool = True,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute both latent (L_ctx) and perceptual (L_real) Fréchet distances on a shared rollout."""
    chunk = int(student.df_chunk_size)
    scored, frames, graded_from, truth = _rollout(
        student, latents, cond_seq, cfg, grad_chunks=int(cfg.grad_chunks), noise=noise
    )
    lat_loss, logs = latent_fd_loss(latent_judges, scored, graded_from=graded_from, centre_on=truth)
    span = (int(decode_chunks) + 1) * chunk
    if scored.shape[2] - span + chunk < graded_from:
        raise ValueError(
            f"scored frames start at latent {scored.shape[2] - span + chunk} but gradients "
            f"only reach from {graded_from}; lower decode_chunks or raise grad_chunks"
        )
    pixels = _decoded_tail(vae, scored, chunk, decode_chunks, checkpoint=decode_checkpoint)
    gt = _decoded_truth(vae, truth, pixel_judges, chunk, decode_chunks)
    pix_loss, pix_logs = fd_loss(pixel_judges, pixels, frame_stride=int(frame_stride), centre_on=gt)
    logs.update(pix_logs)
    logs["fd_graded_from"] = float(graded_from)
    logs["fd_latents"] = float(scored.shape[2])
    logs["fd_rollout_frames"] = float(frames)
    logs["fd_frames"] = float(pixels[:: int(frame_stride)].shape[0])
    return lat_loss, pix_loss, logs


def fd_roll_loss(
    student,
    vae,
    judges: Sequence[FDJudge],
    latents: torch.Tensor,
    cond_seq: torch.Tensor,
    cfg: FDRollConfig,
    *,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    _reject_centred(judges)
    chunk = int(student.df_chunk_size)
    total = latents.shape[2]
    frames = min(int(cfg.self_chunks) * chunk, total)
    frames = (frames // chunk) * chunk
    if frames < chunk * 2:
        raise ValueError(f"need at least two chunks, got self_chunks={cfg.self_chunks}")

    out = staircase_rollout(
        student,
        latents,
        cond_seq,
        total_len=frames,
        history_len=int(cfg.history_len),
        num_steps=int(cfg.num_steps),
        ar_step=int(cfg.ar_step),
        inflight_chunks=int(cfg.inflight_chunks),
        max_cache_chunks=int(cfg.max_cache_chunks),
        sink_frames=int(cfg.sink_frames),
        grad_outer_steps=int(cfg.grad_chunks),
        noise=noise,
    )

    span = (int(cfg.decode_chunks) + 1) * chunk
    tail = out.latents[:, :, max(frames - span, 0) : frames]
    pixels = decode_for_features(vae, tail, chunk, 1, checkpoint=bool(cfg.decode_checkpoint))
    loss, logs = fd_loss(judges, pixels, frame_stride=int(cfg.frame_stride))
    logs["fd_frames"] = float(pixels[:: int(cfg.frame_stride)].shape[0])
    logs["fd_rollout_frames"] = float(frames)
    return loss, logs
