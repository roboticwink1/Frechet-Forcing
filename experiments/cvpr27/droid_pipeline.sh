#!/usr/bin/env bash
# Sequential GPU pipeline for the DROID part of Tables 1, 2 and 5.
# Each step uses all four GPUs and starts as soon as the previous one ends.
#   1. metrics for the released checkpoints (base, ff)
#   2. train fm_only, rf             (no reference statistics needed)
#   3. log the base-vs-FF order-of-magnitude check (scripts/eval/check_droid_magnitude.py).
#      The FD variants (no_real, no_ctx, no_anc) are started by hand once it passes and
#      stats/*.npz exist: GPUS=0,1,2,3 bash experiments/cvpr27/train_droid.sh <variant>
#   4. after each training: replay rollouts (4 shards) + metrics
# Log: outputs/cvpr27/droid_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
wait_for() { while pgrep -u xuehan -f "$1" > /dev/null; do sleep 60; done; }

metrics() {  # $1 = tag
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-2} python scripts/eval/droid_replay_metrics.py \
    --run_dir outputs/cvpr27/droid_replay/$1 > outputs/cvpr27/droid_replay/$1/metrics.log 2>&1
  say "metrics $1 done"; tail -n 6 outputs/cvpr27/droid_replay/$1/metrics.log >> "$LOG"
}

rollout4() {  # $1 = tag, $2 = checkpoint; shards over $ROLLOUT_GPUS, skips existing latents
  local gpus=(${ROLLOUT_GPUS:-0 1 2 3}) i=0
  for g in "${gpus[@]}"; do
    GPU=$g bash experiments/cvpr27/droid_replay_rollout.sh "$1" "$2" --shard $i --num_shards ${#gpus[@]} > /dev/null 2>&1 &
    i=$((i + 1))
  done
  wait
  say "rollout $1 done"
}

train_eval() {  # $1 = variant
  say "train $1 start"
  # One training at a time on the shared GPUs (the Wan pipeline takes the same lock).
  flock outputs/cvpr27/.train.lock env GPUS=0,1,2,3 bash experiments/cvpr27/train_droid.sh "$1" > /dev/null 2>&1
  if [ ! -f outputs/cvpr27/train_droid/$1/last.pt ]; then say "train $1 FAILED"; return; fi
  say "train $1 done"
  rollout4 "$1" outputs/cvpr27/train_droid/$1/last.pt
  metrics "$1" &
}

say "pipeline start"
wait_for "[d]roid_replay_rollout.py"
say "released-checkpoint rollouts finished"
# The evaluation split was revised (7 irreversible episodes replaced): fill in the new ones.
GPU=0 bash experiments/cvpr27/droid_replay_gt.sh > outputs/cvpr27/droid_replay/gt.log 2>&1
# The Wan 240 s generation holds all four GPUs: fill the missing ids on two of them only.
ROLLOUT_GPUS="2 3" rollout4 ff checkpoints/miniworld1b_droid_frechet_forcing.pt
ROLLOUT_GPUS="2 3" rollout4 base checkpoints/MiniWorld_1b_droid.pt
METRIC_GPU=2 metrics ff & M1=$!
METRIC_GPU=3 metrics base & M2=$!
train_eval fm_only
train_eval rf
wait $M1 $M2
if python scripts/eval/check_droid_magnitude.py >> "$LOG" 2>&1; then
  say "magnitude check PASSED: FD variants may now be started by hand"
else
  say "magnitude check FAILED: check the protocol before training any FD variant"
fi
wait; say "pipeline done"
