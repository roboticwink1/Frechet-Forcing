"""DOVER video quality (technical / aesthetic / fused) for uint8 frame windows.

Wraps the official DOVER repository (``DOVER_ROOT``) with its released ``DOVER.pth`` and the
evaluation settings of ``evaluate_one_video.py`` (val-l1080p views, default fusion).
A window is written to a near-lossless temporary mp4 because DOVER samples views from files.
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Dict

import numpy as np
import torch
import yaml

DOVER_ROOT = os.environ.get(
    "DOVER_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "..", "wan", "baselines", "DOVER")
)
MEAN = torch.FloatTensor([123.675, 116.28, 103.53])
STD = torch.FloatTensor([58.395, 57.12, 57.375])


def fuse(technical: float, aesthetic: float) -> float:
    """Default score-level fusion of evaluate_one_video.py, mapped to [0, 1]."""
    x = (technical - 0.1107) / 0.07355 * 0.6104 + (aesthetic + 0.08285) / 0.03774 * 0.3896
    return float(1 / (1 + np.exp(-x)))


def write_mp4(path: str, frames_u8: np.ndarray, fps: int = 16, crf: int = 4, pix_fmt: str = "yuv444p") -> None:
    """H.264 at a low crf (near-lossless by default) so that re-encoding does not bias quality metrics."""
    from torchvision.io import write_video

    write_video(str(path), torch.from_numpy(np.ascontiguousarray(frames_u8)), fps=fps, video_codec="libx264",
                options={"crf": str(crf), "pix_fmt": pix_fmt})


class DoverScorer:
    def __init__(self, weights: str, device="cuda"):
        root = os.path.abspath(DOVER_ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)
        from dover.datasets import UnifiedFrameSampler
        from dover.models import DOVER

        with open(os.path.join(root, "dover.yml")) as fh:
            opt = yaml.safe_load(fh)
        self.device = device
        self.model = DOVER(**opt["model"]["args"]).to(device).eval()
        self.model.load_state_dict(torch.load(weights, map_location=device))
        self.dopt = opt["data"]["val-l1080p"]["args"]
        # exactly as evaluate_one_video.py
        self.samplers = {}
        for k, v in self.dopt["sample_types"].items():
            if "t_frag" not in v:
                self.samplers[k] = UnifiedFrameSampler(v["clip_len"], v["num_clips"], v["frame_interval"])
            else:
                self.samplers[k] = UnifiedFrameSampler(
                    v["clip_len"] // v["t_frag"], v["t_frag"], v["frame_interval"], v["num_clips"]
                )

    @torch.no_grad()
    def score(self, frames_u8: np.ndarray, fps: int = 16) -> Dict[str, float]:
        from dover.datasets import spatial_temporal_view_decomposition

        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            write_mp4(tmp.name, frames_u8, fps)
            views, _ = spatial_temporal_view_decomposition(tmp.name, self.dopt["sample_types"], self.samplers)
        for k, v in views.items():
            n = self.dopt["sample_types"][k].get("num_clips", 1)
            views[k] = (
                ((v.permute(1, 2, 3, 0) - MEAN) / STD).permute(3, 0, 1, 2)
                .reshape(v.shape[0], n, -1, *v.shape[2:]).transpose(0, 1).to(self.device)
            )
        technical, aesthetic = [r.mean().item() for r in self.model(views)]
        return {"dover_technical": technical, "dover_aesthetic": aesthetic, "dover": fuse(technical, aesthetic)}
