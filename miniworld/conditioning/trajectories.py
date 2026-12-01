"""Procedural camera-trajectory utilities for pose-conditioned inference."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch


def _yaw(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(
        [
            [c, 0.0, -s],
            [0.0, 1.0, 0.0],
            [s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _pitch(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, s],
            [0.0, -s, c],
        ],
        dtype=np.float64,
    )


def _look_at(
    eye: np.ndarray,
    target: np.ndarray,
    world_up: np.ndarray = np.array([0.0, -1.0, 0.0]),
) -> Tuple[np.ndarray, np.ndarray]:
    fwd = target - eye
    n = float(np.linalg.norm(fwd))
    if n < 1e-8:
        R = np.eye(3, dtype=np.float64)
        T = -R @ eye
        return R, T
    fwd = fwd / n

    down_world = -world_up
    right = np.cross(down_world, fwd)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
        if abs(float(fwd @ right)) > 0.99:
            right = np.array([0.0, 0.0, 1.0])
    else:
        right = right / rn
    down = np.cross(fwd, right)

    R = np.stack([right, down, fwd], axis=0).astype(np.float64)
    T = -R @ eye
    return R, T


def _build_RT(traj_fn: Callable[[float], Tuple[np.ndarray, np.ndarray]], num_frames: int) -> np.ndarray:
    out = np.zeros((num_frames, 12), dtype=np.float32)
    for i in range(num_frames):
        s = i / max(num_frames - 1, 1)
        R, T = traj_fn(s)
        out[i, :9] = R.reshape(-1)
        out[i, 9:] = T.reshape(-1)
    return out


SUPPORTED_TRAJECTORIES = (
    "static",
    "forward",
    "backward",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "orbit_right",
    "orbit_left",
    "spiral",
    "zoom_in",
    "zoom_out",
)


def build_custom_trajectory(
    traj_type: str,
    num_frames: int,
    focal_norm: float = 0.7,
    magnitude: float = 1.0,
) -> torch.Tensor:
    """Build a ``(num_frames, 16)`` pose sequence for a named procedural camera path."""
    if traj_type not in SUPPORTED_TRAJECTORIES:
        raise ValueError(
            f"Unknown trajectory '{traj_type}'. "
            f"Supported: {SUPPORTED_TRAJECTORIES}"
        )

    I = np.eye(3, dtype=np.float64)
    Z = np.zeros(3, dtype=np.float64)
    PI = math.pi

    def f_static(s):
        return I, Z

    def f_forward(s):
        d = 0.5 * magnitude * s
        return I, np.array([0.0, 0.0, -d])

    def f_backward(s):
        d = 0.5 * magnitude * s
        return I, np.array([0.0, 0.0, d])

    def f_pan_right(s):
        return _yaw(+(PI / 6) * magnitude * s), Z

    def f_pan_left(s):
        return _yaw(-(PI / 6) * magnitude * s), Z

    def f_tilt_up(s):
        return _pitch(+(PI / 6) * magnitude * s), Z

    def f_tilt_down(s):
        return _pitch(-(PI / 6) * magnitude * s), Z

    def _orbit(sign: float):
        def fn(s):
            a = sign * (PI / 3) * s
            r = 1.0 * magnitude
            target = np.array([0.0, 0.0, r])
            eye = np.array([r * math.sin(a), 0.0, r * (1.0 - math.cos(a))])
            return _look_at(eye, target)
        return fn

    def f_spiral(s):
        a = (PI / 3) * s
        r = 1.0 * magnitude
        target = np.array([0.0, 0.0, r])
        eye = np.array(
            [r * math.sin(a), -0.2 * magnitude * s, r * (1.0 - math.cos(a))]
        )
        return _look_at(eye, target)

    rt_dispatch = {
        "static": f_static,
        "forward": f_forward,
        "backward": f_backward,
        "pan_left": f_pan_left,
        "pan_right": f_pan_right,
        "tilt_up": f_tilt_up,
        "tilt_down": f_tilt_down,
        "orbit_left": _orbit(-1.0),
        "orbit_right": _orbit(+1.0),
        "spiral": f_spiral,
        "zoom_in": f_static,
        "zoom_out": f_static,
    }
    RT = _build_RT(rt_dispatch[traj_type], num_frames)

    K = np.zeros((num_frames, 4), dtype=np.float32)
    for i in range(num_frames):
        s = i / max(num_frames - 1, 1)
        if traj_type == "zoom_in":
            scale = 1.0 + 0.5 * magnitude * s
        elif traj_type == "zoom_out":
            scale = 1.0 / (1.0 + 0.5 * magnitude * s)
        else:
            scale = 1.0
        K[i, 0] = focal_norm * scale
        K[i, 1] = focal_norm * scale
        K[i, 2] = 0.5
        K[i, 3] = 0.5

    pose16 = np.concatenate([K, RT], axis=1)
    return torch.from_numpy(pose16).to(torch.float32)


def load_init_image(path: str, resize_h: int, resize_w: int) -> torch.Tensor:
    """Load an image or first frame of a video as a ``(H, W, C)`` tensor in ``[-1, 1]``."""
    p = Path(path)
    assert p.exists(), f"--init_image not found: {path}"
    suffix = p.suffix.lower()

    if suffix in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        import torchvision.io
        frames, _, _ = torchvision.io.read_video(
            os.fspath(p), pts_unit="sec", output_format="TCHW",
        )
        if frames.shape[0] == 0:
            raise RuntimeError(f"--init_image video decoded 0 frames: {path}")
        img = frames[0:1].float() / 255.0
    else:
        from PIL import Image
        with Image.open(p) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
        img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    if tuple(img.shape[-2:]) != (resize_h, resize_w):
        img = torch.nn.functional.interpolate(
            img, size=(resize_h, resize_w), mode="bilinear", align_corners=False,
        )
    img = img.squeeze(0).permute(1, 2, 0).contiguous()
    img = img * 2.0 - 1.0
    return img
