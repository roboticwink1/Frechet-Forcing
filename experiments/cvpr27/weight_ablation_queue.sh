#!/usr/bin/env bash
# Loss-weight sensitivity on DROID (MiniWorld-1B, author protocol): full FF with one weight moved
# at a time over {0.1, 0.5, 2} (0 and 1 are the component ablation and ff_retrain). Each run is
# 225 steps of the DROID recipe followed by droid_paper_eval.sh. Runs after the LingBot FD-term
# protocol releases the lock. Log: outputs/cvpr27/droid_pipeline.log
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
W=outputs/cvpr27/wan_pipeline.log
AFTER=${AFTER:-LingBot FD-term protocol finished}  # log line in $W that releases this queue
count() { local n; n=$(grep -c "$AFTER" $W 2>/dev/null); echo ${n:-0}; }
seen=$(count)
until [ $(count) -gt $seen ]; do sleep 300; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "weight ablation queue start"
for spec in "anc0.1:--fm_weight 0.1" "anc0.5:--fm_weight 0.5" "anc2:--fm_weight 2.0" \
            "ctx0.1:--latent_fd_weight 0.1" "ctx0.5:--latent_fd_weight 0.5" "ctx2:--latent_fd_weight 2.0" \
            "real0.1:--fd_weight 0.1" "real0.5:--fd_weight 0.5" "real2:--fd_weight 2.0"; do
  tag=${spec%%:*}; T=outputs/cvpr27/train_droid/w_$tag
  if [ ! -f $T/last.pt ]; then
    say "train weight $tag start"
    GPUS=0,1,2,3 OUT=$T bash experiments/cvpr27/train_droid.sh ff ${spec#*:} > /dev/null 2>&1
  fi
  if [ -f $T/last.pt ]; then
    GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh w_$tag $T/last.pt \
      && say "DROID protocol w_$tag done" || say "DROID protocol w_$tag FAILED"
  else
    say "train weight $tag FAILED"
  fi
done
flock -u 8
say "weight ablation queue finished"
