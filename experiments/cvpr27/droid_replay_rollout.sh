#!/usr/bin/env bash
# Table 1/2 (DROID): 4,093-frame forward-backward replay rollouts on 32 held-out episodes.
# Usage: GPU=2 bash experiments/cvpr27/droid_replay_rollout.sh <tag> <checkpoint> [extra args]
# Results: outputs/cvpr27/droid_replay/<tag>/{latents,rollout.log}  (add --write_video for mp4)
# The shared ground truth comes from experiments/cvpr27/droid_replay_gt.sh.
set -euo pipefail
TAG=$1; CKPT=$2; shift 2
GPU=${GPU:-0}
ROOT=outputs/cvpr27/droid_replay
mkdir -p "$ROOT/$TAG"
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. python scripts/eval/droid_replay_rollout.py \
  --checkpoint "$CKPT" \
  --episodes assets/eval_splits/droid_replay_32.json \
  --out_dir "$ROOT/$TAG" \
  --total_latents 1024 --seed 100 \
  "$@" 2>&1 | grep --line-buffered -v -i warn | tee -a "$ROOT/$TAG/rollout.log"
