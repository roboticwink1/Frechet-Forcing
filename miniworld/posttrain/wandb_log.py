"""W&B helpers for post-training."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from miniworld.posttrain.common import is_main_process
from miniworld.vae.codec import print0, vae_decode


def add_wandb_args(parser: argparse.ArgumentParser, *, image_log_every: int) -> None:
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log metrics and videos to W&B.",
    )
    parser.add_argument("--wandb_project", default="miniworld")
    parser.add_argument("--wandb_name", default=None)
    parser.add_argument("--image_log_every", type=int, default=image_log_every)
    parser.add_argument("--video_log_fps", type=int, default=8)
    parser.add_argument(
        "--require_wandb",
        action=argparse.BooleanOptionalAction,
        default=False,
    )


def default_wandb_name(output_dir: str) -> str:
    out_dir = Path(output_dir).resolve()
    return f"{out_dir.parent.name}_{out_dir.name}" if out_dir.parent.name else out_dir.name


def init_posttrain_wandb(
    args: argparse.Namespace,
    extra_config: Optional[Mapping[str, Any]] = None,
) -> Any:
    strict = bool(getattr(args, "require_wandb", False))
    if not getattr(args, "wandb", False):
        if strict:
            raise RuntimeError("--require_wandb set but --no-wandb was passed")
        return None
    if not is_main_process():
        return None
    try:
        import wandb
    except ImportError as exc:
        if strict:
            raise RuntimeError("--require_wandb set but wandb is not installed") from exc
        print0("[W&B] wandb is not installed, skipping logging (pip install wandb)")
        return None
    if not args.wandb_name:
        args.wandb_name = default_wandb_name(args.output_dir)
    config = vars(args).copy()
    if extra_config:
        config.update(extra_config)
    try:
        run = wandb.init(project=args.wandb_project, name=args.wandb_name, config=config)
        print0(f"[W&B] logging to project={args.wandb_project} name={args.wandb_name}")
        return run
    except Exception as exc:  # noqa: BLE001
        if strict:
            raise RuntimeError(f"--require_wandb set but wandb.init failed: {exc}") from exc
        print0(f"[W&B] init failed ({exc}), continuing without logging")
        return None


def finish_wandb(run: Any) -> None:
    if run is None:
        return
    try:
        run.finish()
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] finish failed ({exc})")


def is_scalar(value: Any) -> bool:
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return True
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        return True
    return False


def log_metrics(run: Any, metrics: Mapping[str, Any], step: int) -> None:
    if run is None:
        return
    payload = {k: float(v) for k, v in metrics.items() if is_scalar(v)}
    if not payload:
        return
    try:
        run.log(payload, step=step)
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] metric log failed ({exc})")


def rgb_cthw_to_uint8(rgb: torch.Tensor) -> np.ndarray:
    """``(C, T, H, W)`` in ``[-1, 1]`` -> ``(T, C, H, W)`` uint8."""
    return ((rgb.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 0, 2, 3).cpu().numpy()


def hstack_uint8(clips: Sequence[np.ndarray]) -> np.ndarray:
    t_len = min(c.shape[0] for c in clips)
    return np.concatenate([c[:t_len] for c in clips], axis=3)


def decode_latent_uint8(vae: Any, latents: torch.Tensor, *, max_frames: Optional[int] = None) -> np.ndarray:
    z = latents[:1].float()
    if max_frames is not None and z.shape[2] > max_frames:
        z = z[:, :, -max_frames:]
    return rgb_cthw_to_uint8(vae_decode(vae, z)[0])


def load_rank0_vae(vae_checkpoint: Optional[str]) -> Any:
    if not vae_checkpoint:
        return None
    from miniworld.vae.codec import load_wan22_vae

    try:
        return load_wan22_vae(SimpleNamespace(vae_checkpoint=vae_checkpoint))
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] VAE load failed ({exc}), video logging disabled")
        return None


def log_videos(
    run: Any,
    videos: Dict[str, tuple[np.ndarray, str]],
    step: int,
    *,
    fps: int = 8,
) -> None:
    if run is None or not videos:
        return
    try:
        import wandb
    except ImportError:
        return
    payload = {}
    for key, (array, caption) in videos.items():
        use_fps = 2 if array.shape[0] <= 4 else fps
        payload[key] = wandb.Video(array, fps=use_fps, format="mp4", caption=caption)
    try:
        run.log(payload, step=step)
    except Exception as exc:  # noqa: BLE001
        print0(f"[W&B] video log failed ({exc})")
