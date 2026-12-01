#!/usr/bin/env bash
# Run-to-run variance on DROID (MiniWorld-1B, author protocol): the full FF retrain with two more
# seeds (ff_retrain is seed 0) and the off-trend ctx0.1 point of the weight ablation with seed 1.
# Each run is 225 steps of the DROID recipe followed by droid_paper_eval.sh. Runs after the weight
# ablation queue releases the lock. Log: outputs/cvpr27/droid_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
AFTER=${AFTER:-weight ablation queue finished}  # log line in $LOG that releases this queue
count() { local n; n=$(grep -c "$AFTER" $LOG 2>/dev/null); echo ${n:-0}; }
seen=$(count)
until [ $(count) -gt $seen ]; do sleep 300; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "seed queue start"
for spec in "ff_s1:--seed 1" "ff_s2:--seed 2" "w_ctx0.1_s1:--latent_fd_weight 0.1 --seed 1"; do
  tag=${spec%%:*}; T=outputs/cvpr27/train_droid/seeds/$tag
  if [ ! -f $T/last.pt ]; then
    say "train seed run $tag start"
    GPUS=0,1,2,3 OUT=$T bash experiments/cvpr27/train_droid.sh ff ${spec#*:} > /dev/null 2>&1
  fi
  if [ -f $T/last.pt ]; then
    GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh $tag $T/last.pt \
      && say "DROID protocol $tag done" || say "DROID protocol $tag FAILED"
  else
    say "train seed run $tag FAILED"
  fi
done
flock -u 8
say "seed queue finished"
