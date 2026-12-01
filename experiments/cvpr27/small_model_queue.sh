#!/usr/bin/env bash
# Appendix: does Fréchet Forcing transfer to the 0.5B MiniWorld? Post-trains the released 0.5B
# DROID model with the 1B recipe unchanged (ff and the fm_only control) and scores base, fm_only
# and ff with the authors' DROID protocol. Runs after the LingBot appendix ablation.
# Log: outputs/cvpr27/droid_pipeline.log; results: outputs/cvpr27/paper_droid/droid05_<tag>/
set -uo pipefail
export PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH PYTHONPATH=.
LOG=outputs/cvpr27/droid_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
W=outputs/cvpr27/wan_pipeline.log
AFTER=${AFTER:-LingBot FD-term ablation done}  # log line in $W that releases this queue
seen=$(grep -c "$AFTER" $W)
until [ $(grep -c "$AFTER" $W) -gt $seen ]; do sleep 120; done
exec 8> outputs/cvpr27/.train.lock
flock 8
export WM_MODEL=0.5B TEACHER=checkpoints/MiniWorld_0_5b_droid.pt
say "0.5B queue start"
GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh droid05_base $TEACHER \
  && say "DROID protocol droid05_base done" || say "DROID protocol droid05_base FAILED"
for v in ff fm_only; do
  T=outputs/cvpr27/train_droid05/$v
  [ -f $T/last.pt ] || { say "train 0.5B $v start"; GPUS=0,1,2,3 OUT=$T bash experiments/cvpr27/train_droid.sh $v > /dev/null 2>&1; }
  if [ -f $T/last.pt ]; then
    GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh droid05_$v $T/last.pt \
      && say "DROID protocol droid05_$v done" || say "DROID protocol droid05_$v FAILED"
  else
    say "train 0.5B $v FAILED"
  fi
done
flock -u 8
say "0.5B queue finished"
