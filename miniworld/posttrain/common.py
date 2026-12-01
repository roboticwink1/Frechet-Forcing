"""Shared helpers for MiniWorld post-training."""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from miniworld.denoiser import DenoiserConfig, DiffusionForcingDenoiser, build_denoiser_from_mode
from miniworld.sample import (
    load_weights,
    read_checkpoint,
    resolve_latent_frames,
    resolve_wm_model,
    warn_on_timestep_shift_mismatch,
)
from miniworld.vae.codec import print0


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared MiniWorld model and Diffusion Forcing CLI flags."""
    parser.add_argument("--wm_model", choices=["B", "L", "0.5B", "1B", "3B"], default="1B")
    parser.add_argument("--resize_h", type=int, default=240)
    parser.add_argument("--resize_w", type=int, default=320)
    parser.add_argument("--latent_channels", type=int, default=48)
    parser.add_argument("--spatial_downsample", type=int, default=16)
    parser.add_argument("--wm_mlp_ratio", type=float, default=4.0)
    parser.add_argument("--wm_use_qknorm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wm_use_checkpoint", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--wm_adaln_mode",
        dest="adaln_mode",
        choices=["adaln_lora"],
        default="adaln_lora",
    )
    parser.add_argument("--wm_cond_dropout_prob", dest="cond_dropout_prob", type=float, default=0.1)
    parser.add_argument("--df_chunk_size", type=int, default=2)
    parser.add_argument("--df_ardiff_step", type=int, default=1)
    parser.add_argument("--timestep_baseshift", type=float, default=2.667)
    parser.add_argument("--timestep_shift", type=float, default=-1.0)
    parser.add_argument("--pose_enc_freq", type=int, default=15)
    parser.add_argument("--action_camera_views", default="exterior_image_1_left")
    parser.add_argument("--action_keys", default="cartesian_position,gripper_position")
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--cfg_interval_min", type=float, default=0.1)
    parser.add_argument("--cfg_interval_max", type=float, default=1.0)
    parser.add_argument("--num_sampling_steps", type=int, default=8)


def build_denoiser_from_args(args: argparse.Namespace) -> DiffusionForcingDenoiser:
    cfg_kwargs = vars(args).copy()
    cfg_kwargs.update(
        latent_size=(args.resize_h // args.spatial_downsample, args.resize_w // args.spatial_downsample),
    )
    cfg = DenoiserConfig(**cfg_kwargs)
    denoiser = build_denoiser_from_mode(cfg)
    assert isinstance(denoiser, DiffusionForcingDenoiser)
    return denoiser


def load_teacher(
    checkpoint: str,
    args: argparse.Namespace,
    device: torch.device,
    *,
    eval_mode: bool = True,
) -> Tuple[DiffusionForcingDenoiser, Dict[str, object]]:
    """Load EMA weights into a denoiser configured from ``args`` and checkpoint metadata."""
    weights, meta = read_checkpoint(checkpoint)
    args.latent_frames = resolve_latent_frames(weights, meta, args)
    args.wm_model = resolve_wm_model(meta, args)
    denoiser = build_denoiser_from_args(args).to(device)
    load_weights(weights, denoiser)
    if int(meta.get("trained_num_frames", 0)) > 0:
        denoiser.trained_num_frames = int(meta["trained_num_frames"])
    warn_on_timestep_shift_mismatch(meta, denoiser)
    if eval_mode:
        denoiser.eval()
        denoiser.requires_grad_(False)
    print0(f"[PostTrain] loaded teacher {checkpoint} wm={args.wm_model} frames={args.latent_frames}")
    return denoiser, meta


def clone_trainable_student(teacher: DiffusionForcingDenoiser) -> DiffusionForcingDenoiser:
    """Deep-copy teacher weights into a trainable student."""
    student = copy.deepcopy(teacher)
    student.train()
    student.requires_grad_(True)
    return student


@contextlib.contextmanager
def no_cond_dropout(*modules: object) -> Iterator[None]:
    """Disable conditioning dropout inside ``modules`` for the duration of the block."""
    saved: List[Tuple[object, float]] = []
    for module in modules:
        subs = module.modules() if isinstance(module, nn.Module) else [module]
        for sub in subs:
            if getattr(sub, "cond_dropout_prob", 0.0):
                saved.append((sub, sub.cond_dropout_prob))
                sub.cond_dropout_prob = 0.0
    try:
        yield
    finally:
        for sub, prev in saved:
            sub.cond_dropout_prob = prev


def without_cond_dropout(fn):
    """Decorator disabling conditioning dropout on ``fn``'s first argument."""

    @functools.wraps(fn)
    def wrapper(student, *args, **kwargs):
        with no_cond_dropout(student):
            return fn(student, *args, **kwargs)

    return wrapper


def velocity_to_x0(z: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Recover ``x0 = z + t * v`` from Rectified Flow velocity ``v = x0 - eps``."""
    if t.dim() == 1:
        t_view = t.view(-1, 1, 1, 1, 1)
    elif t.dim() == 2:
        t_view = t.view(t.shape[0], 1, t.shape[1], 1, 1)
    else:
        t_view = t
    return z + t_view * v


def add_noise_rf(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Rectified Flow interpolant ``z = (1 - t) * x0 + t * noise``."""
    if t.dim() == 1:
        t_view = t.view(-1, 1, 1, 1, 1)
    elif t.dim() == 2:
        t_view = t.view(t.shape[0], 1, t.shape[1], 1, 1)
    else:
        t_view = t
    return (1.0 - t_view) * x0 + t_view * noise


def broadcast_t(t_scalar: float, b: int, n_frames: int, device, dtype) -> torch.Tensor:
    return torch.full((b, n_frames), float(t_scalar), device=device, dtype=dtype)


def save_posttrain_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    *,
    global_step: int,
    meta: Dict[str, object],
    ema_model: Optional[nn.Module] = None,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "ema_model": (ema_model or model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "global_step": int(global_step),
        "meta": meta,
    }
    payload.update(extra or {})
    torch.save(payload, path)
    print0(f"[PostTrain] saved {path}")


def add_resume_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-resume from the latest step checkpoint or last.pt in --output_dir.",
    )


def step_from_checkpoint_name(path: str | Path) -> Optional[int]:
    stem = Path(path).stem
    suffix = stem.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None


def latest_step_checkpoint(output_dir: str | Path, prefix: str) -> Optional[str]:
    """Return highest ``{prefix}_XXXXXXXX.pt`` in ``output_dir``, else ``last.pt``."""
    out = Path(output_dir)
    steps = sorted(p for p in out.glob(f"{prefix}_*.pt") if step_from_checkpoint_name(p) is not None)
    if steps:
        return os.fspath(steps[-1])
    last = out / "last.pt"
    return os.fspath(last) if last.exists() else None


def load_posttrain_student_ckpt(
    path: str,
    model: nn.Module,
    ema_model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extras: Optional[Dict[str, object]] = None,
) -> int:
    """Load a ``save_posttrain_checkpoint`` payload and return ``global_step``."""
    ckpt = torch.load(path, map_location="cpu")
    if extras is not None:
        standard = {"model", "ema_model", "optimizer", "global_step", "meta"}
        extras.update({k: v for k, v in ckpt.items() if k not in standard})
    model_sd = ckpt.get("model") or ckpt.get("ema_model")
    model.load_state_dict(model_sd, strict=True)
    if ema_model is not None and ckpt.get("ema_model") is not None:
        ema_model.load_state_dict(ckpt["ema_model"], strict=True)
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    step = int(ckpt.get("global_step", 0))
    print0(f"[PostTrain] resumed {path} global_step={step}")
    return step


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def allreduce_grads(model: nn.Module, dist_info: Dict[str, int | bool]) -> None:
    """Average gradients across ranks when training without a DDP wrapper."""
    if not dist_info.get("distributed"):
        return
    import torch.distributed as dist

    world = max(int(dist_info["world_size"]), 1)
    for p in model.parameters():
        if p.grad is None:
            continue
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world)


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def setup_distributed() -> Dict[str, int | bool]:
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
    return {"world_size": world_size, "rank": rank, "local_rank": local_rank, "distributed": distributed}


def cleanup_distributed(distributed: bool) -> None:
    import torch.distributed as dist

    if distributed and dist.is_initialized():
        dist.destroy_process_group()
