"""Fréchet Forcing on Wan2.1-T2V-1.3B (Self Forcing initialisation).

The Wan model, VAE, text encoder and streaming KV-cache code come from the LongLive
codebase (itself built on Self Forcing). Point ``LONGLIVE_ROOT`` at a LongLive1.0 checkout
and run from a directory that contains ``wan_models/Wan2.1-T2V-1.3B``.
"""

import os
import sys

LONGLIVE_ROOT = os.environ.get(
    "LONGLIVE_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "..", "wan", "baselines", "LongLive", "LongLive1.0"),
)
if LONGLIVE_ROOT not in sys.path:
    sys.path.insert(0, os.path.abspath(LONGLIVE_ROOT))

# Wan2.1 latent geometry at 480x832.
LATENT_CHANNELS = 16
LATENT_HW = (60, 104)
FRAME_TOKENS = 1560
FRAMES_PER_BLOCK = 3
