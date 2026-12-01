#!/usr/bin/env bash
# Shared ground truth (real-episode VAE latents + replay index) for the DROID replay protocol.
set -euo pipefail
CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=. python scripts/eval/droid_replay_gt.py "$@"
