"""Ctrl-World loading, DROID episodes in its format, and its deployed autoregressive rollout.

``CtrlWorldRunner.step`` is one call of ``scripts/rollout_replay_traj.py``'s ``forward_wm``: the
6 history latents picked by ``HISTORY_IDX`` from the rollout buffer, the current frame as SVD's
image condition, the 6 history states plus the next 5 states (normalised to the 1st/99th
percentiles of DROID) and the instruction, 50 EDM Euler steps without guidance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ctrlworld_ff import CTRLWORLD_ROOT, HISTORY_IDX, NUM_FRAMES, NUM_HISTORY, RGB_SKIP, VIEW_HW, VIEWS, use_ctrlworld

use_ctrlworld()


@dataclass
class CtrlWorldPaths:
    ckpt: str  # the released checkpoint, or a ``train.py`` step (its trainable weights over ``base``)
    svd: str = f"{CTRLWORLD_ROOT}/weights/svd"
    clip: str = f"{CTRLWORLD_ROOT}/weights/clip"
    stat: str = f"{CTRLWORLD_ROOT}/dataset_meta_info/droid/stat.json"
    base: str = f"{CTRLWORLD_ROOT}/weights/ctrl-world/checkpoint-10000.pt"


def model_args(paths: CtrlWorldPaths, steps: int = 50) -> SimpleNamespace:
    """The inference fields of Ctrl-World's ``config.wm_args``."""
    from config import wm_args

    base = wm_args(task_type="replay")
    args = SimpleNamespace(**{k: getattr(base, k) for k in dir(base) if not k.startswith("_") and not callable(getattr(base, k))})
    args.svd_model_path, args.clip_model_path, args.ckpt_path = paths.svd, paths.clip, paths.ckpt
    args.num_inference_steps = int(steps)
    return args


def load_ctrlworld(paths: CtrlWorldPaths, device, dtype=torch.bfloat16, steps: int = 50):
    from models.ctrl_world import CrtlWorld

    args = model_args(paths, steps)
    model = CrtlWorld(args)
    state = torch.load(paths.ckpt, map_location="cpu")
    if "generator" in state:  # a Fréchet Forcing step: trainable weights only
        model.load_state_dict(torch.load(paths.base, map_location="cpu"))
        missing = set(state["generator"]) - set(model.state_dict())
        if missing:
            raise KeyError(f"{paths.ckpt}: unknown keys {sorted(missing)[:3]}")
        model.load_state_dict(state["generator"], strict=False)
    else:
        model.load_state_dict(state)
    return model.to(device).to(dtype).eval(), args


class CtrlWorldRunner:
    def __init__(self, model, args, stat_path: str):
        self.model, self.args = model, args
        stat = json.loads(Path(stat_path).read_text())
        self.lo = np.asarray(stat["state_01"])[None]
        self.hi = np.asarray(stat["state_99"])[None]

    @property
    def vae(self):
        return self.model.pipeline.vae

    def normalise(self, states: np.ndarray) -> np.ndarray:
        return np.clip(2 * (states - self.lo) / (self.hi - self.lo + 1e-8) - 1, -1, 1)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames`` (V, T, 3, 192, 320) in [-1, 1] -> stacked latents (T, 4, 72, 40)."""
        vae = self.vae
        lat = []
        for view in frames:
            z = [vae.encode(view[i : i + 32].to(vae.dtype)).latent_dist.sample() for i in range(0, len(view), 32)]
            lat.append(torch.cat(z) * vae.config.scaling_factor)
        return torch.cat(lat, dim=2)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Stacked latents (T, 4, 72, 40) -> uint8 frames (T, 3, 576, 320), as ``forward_wm`` decodes."""
        vae, chunk = self.vae, int(self.args.decode_chunk_size)
        out = []
        for i in range(0, len(latents), chunk):
            z = latents[i : i + chunk] / vae.config.scaling_factor
            out.append(vae.decode(z.to(vae.dtype), num_frames=len(z)).sample)
        x = ((torch.cat(out).float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        return x.cpu()

    @torch.no_grad()
    def step(self, history: torch.Tensor, current: torch.Tensor, states: np.ndarray, text: Optional[str]) -> torch.Tensor:
        """History latents (6, 4, 72, 40), current frame latent (4, 72, 40), states (11, 7) -> latents (5, 4, 72, 40)."""
        from models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline

        args, model = self.args, self.model
        dtype, device = next(model.parameters()).dtype, current.device
        action = torch.tensor(self.normalise(states))[None].to(device, dtype)
        token = model.action_encoder(action, [text] if text is not None else None, model.tokenizer, model.text_encoder)
        _, latents = CtrlWorldDiffusionPipeline.__call__(
            model.pipeline,
            image=current[None].to(dtype),
            text=token,
            width=args.width,
            height=int(args.height * 3),
            num_frames=NUM_FRAMES,
            history=history[None].to(dtype),
            num_inference_steps=args.num_inference_steps,
            decode_chunk_size=args.decode_chunk_size,
            max_guidance_scale=args.guidance_scale,
            fps=args.fps,
            motion_bucket_id=args.motion_bucket_id,
            mask=None,
            output_type="latent",
            return_dict=False,
            frame_level_cond=True,
        )
        return latents[0]


def droid_episode(root: str, episode: int) -> Dict[str, object]:
    """One DreamZero-DROID episode at 15 Hz: the three views (V, T, 3, 192, 320) in [-1, 1] and
    the 7-d end-effector states (T, 7): cartesian position and gripper, as Ctrl-World's annotation."""
    import pandas as pd
    from decord import VideoReader, cpu

    chunk = episode // 1000
    df = pd.read_parquet(f"{root}/data/chunk-{chunk:03d}/episode_{episode:06d}.parquet")
    state = np.stack(df["observation.state"].values)
    states = np.concatenate([state[:, 0:6], state[:, 6:7]], axis=1)
    views = []
    for view in VIEWS:
        vr = VideoReader(f"{root}/videos/chunk-{chunk:03d}/observation.images.{view}/episode_{episode:06d}.mp4", ctx=cpu(0))
        x = torch.from_numpy(vr.get_batch(range(len(vr))).asnumpy()).permute(0, 3, 1, 2).float() / 255 * 2 - 1
        views.append(F.interpolate(x, size=VIEW_HW, mode="bilinear", align_corners=False))
    n = min(len(states), *(len(v) for v in views))
    return {"videos": torch.stack([v[:n] for v in views]), "states": states[:n]}


def rollout(runner: CtrlWorldRunner, first: torch.Tensor, states: np.ndarray, text: Optional[str], n_frames: int) -> torch.Tensor:
    """Replay ``states`` (>= n_frames, 7) at 5 Hz from the first frame's latent (4, 72, 40).

    Returns the generated latents (n_frames, 4, 72, 40); latent 0 is the given first frame.
    """
    step = NUM_FRAMES - 1
    calls = -(-(n_frames - 1) // step)
    states = np.concatenate([states, np.repeat(states[-1:], calls * step + 1 - len(states), 0)]) if len(states) < calls * step + 1 else states
    buf: List[torch.Tensor] = [first] * (NUM_HISTORY * 4)
    buf_states: List[np.ndarray] = [states[0:1]] * (NUM_HISTORY * 4)
    out = [first]
    for i in range(calls):
        s = i * step
        future = states[s : s + NUM_FRAMES]
        his_states = np.concatenate([buf_states[j] for j in HISTORY_IDX])
        history = torch.stack([buf[j] for j in HISTORY_IDX])
        lat = runner.step(history, buf[-1], np.concatenate([his_states, future]), text)
        out.extend(lat[1:])
        buf.append(lat[-1])
        buf_states.append(future[-1:])
    return torch.stack(out[:n_frames])


def frames_5hz(index_15hz: np.ndarray) -> np.ndarray:
    """The 5 Hz subsequence of a 15 Hz frame index (every ``RGB_SKIP``-th)."""
    return index_15hz[::RGB_SKIP]
