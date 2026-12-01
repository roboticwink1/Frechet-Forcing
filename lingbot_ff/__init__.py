"""Fréchet Forcing on LingBot-World 2.0 (1.3B causal-fast, camera-controlled image-to-video).

LingBot's DiT is Wan2.1-1.3B with image-conditioning channels and a Plücker camera branch; its
VAE and umT5 text encoder are byte-identical to Wan2.1's. LingBot and LongLive both ship a
top-level package called ``wan``, so a process uses one of them: data preparation and reference
statistics go through ``wan_ff`` (LongLive wrappers, same VAE / text encoder), training and
sampling call ``use_lingbot()`` first and import LingBot's ``wan``. Point ``LINGBOT_ROOT`` at the
LingBot checkout (default ``../lingbot/lingbot-world-v2``).
"""

import os
import sys

LINGBOT_ROOT = os.environ.get(
    "LINGBOT_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "lingbot", "lingbot-world-v2")
)

# geometry of the 480*832-area I2V setting: 464x832 frames, 58x104 latents, 2x2 patches
H, W = 464, 832
LATENT_HW = (58, 104)
FRAME_TOKENS = 29 * 52
FRAMES_PER_BLOCK = 3
FPS = 16


def use_lingbot() -> None:
    """Put LingBot's ``wan`` package first on the import path (before any ``wan`` import)."""
    import wan_ff  # noqa: F401  (its LongLive path goes in first, then LingBot's ahead of it)

    if "wan" in sys.modules and not sys.modules["wan"].__file__.startswith(os.path.abspath(LINGBOT_ROOT)):
        raise RuntimeError("LongLive's wan package is already imported in this process")
    root = os.path.abspath(LINGBOT_ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
