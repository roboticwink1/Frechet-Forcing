"""Fréchet Forcing on Ctrl-World (Guo et al., ICLR 2026), the DROID world model built on SVD.

Ctrl-World predicts the three DROID cameras (exterior 1, exterior 2, wrist) stacked vertically at
192x320 each, 5 Hz, from 6 history frames and the next 5 end-effector states (xyz, Euler angles,
gripper), with SVD's EDM sampler (50 Euler steps, no guidance). Each call returns 5 frames whose
first is the last frame of the previous call, so a rollout advances 4 frames (0.8 s) per call.
Point ``CTRLWORLD_ROOT`` at the checkout of https://github.com/Robert-gyj/Ctrl-World
(default ``../ctrl-world``); ``use_ctrlworld()`` puts it on the import path.
"""

import os
import sys

CTRLWORLD_ROOT = os.environ.get("CTRLWORLD_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "ctrl-world"))

VIEWS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")
VIEW_NAMES = ("ext1", "ext2", "wrist")  # short names, e.g. of per-view statistics files
VIEW_HW = (192, 320)
LATENT_HW = (24, 40)  # per view; the model sees (72, 40)
RGB_SKIP = 3  # DROID's 15 Hz to the model's 5 Hz
NUM_HISTORY = 6
NUM_FRAMES = 5
HISTORY_IDX = (0, 0, -8, -6, -4, -2)  # history slots read from the rollout buffer (rollout_replay_traj.py)


def use_ctrlworld() -> None:
    """Put the Ctrl-World checkout (its ``models`` and ``config`` modules) first on the import path."""
    root = os.path.abspath(CTRLWORLD_ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
