#!/usr/bin/env bash
# Second stage of the DROID queue (after droid_pipeline.sh trained fm_only), with Wan first:
#   1. metrics for the fm_only replay rollouts once they are done
#   2. wait until the Wan pipeline has trained both of its variants (Table 3 has priority
#      for the shared training lock)
#   3. train rf, no_real, no_ctx, no_anc one at a time, each followed by replay rollouts
#      (4 shards) and metrics
# Log: outputs/cvpr27/droid_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
WAN_LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
wait_for() { while pgrep -u xuehan -f "$1" > /dev/null; do sleep 60; done; }

metrics() {  # $1 = tag
  CUDA_VISIBLE_DEVICES=${METRIC_GPU:-2} python scripts/eval/droid_replay_metrics.py \
    --run_dir outputs/cvpr27/droid_replay/$1 > outputs/cvpr27/droid_replay/$1/metrics.log 2>&1
  say "metrics $1 done"; tail -n 6 outputs/cvpr27/droid_replay/$1/metrics.log >> "$LOG"
}

rollout4() {  # $1 = tag, $2 = checkpoint; skips existing latents
  local i=0
  for g in 0 1 2 3; do
    GPU=$g bash experiments/cvpr27/droid_replay_rollout.sh "$1" "$2" --shard $i --num_shards 4 > /dev/null 2>&1 &
    i=$((i + 1))
  done
  wait
  say "rollout $1 done"
}

say "queue start"
wait_for "[d]roid_replay_rollout.py"
rollout4 fm_only outputs/cvpr27/train_droid/fm_only/last.pt  # no-op unless a shard died
metrics fm_only &

say "waiting for the Wan trainings"
until grep -q -E "train fm_only (done|FAILED)" "$WAN_LOG"; do sleep 300; done
for v in rf no_real no_ctx no_anc; do
  say "train $v start"
  flock outputs/cvpr27/.train.lock env GPUS=0,1,2,3 bash experiments/cvpr27/train_droid.sh "$v" > /dev/null 2>&1
  if [ ! -f outputs/cvpr27/train_droid/$v/last.pt ]; then say "train $v FAILED"; continue; fi
  say "train $v done"
  rollout4 "$v" outputs/cvpr27/train_droid/$v/last.pt
  metrics "$v" &
done
wait
say "queue done"
