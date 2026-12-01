#!/usr/bin/env bash
# Appendix ablation of the two FD terms on LingBot (the main ablation is on MiniWorld DROID):
# ctx_only (GPUs 0,1) and real_only (GPUs 2,3), scored with the 225 s drift probe (gen_sekai.sh).
# Runs last: waits for the DROID ablation queue that follows the Wan sf_long pipeline.
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
D=outputs/cvpr27/droid_pipeline.log
AFTER=${AFTER:-DROID queue done (no_real}  # log line that releases this run
count() { local n; n=$(grep -c "$AFTER" $D 2>/dev/null); echo ${n:-0}; }  # grep -c prints 0 itself on no match
seen=$(count)
until [ $(count) -gt $seen ]; do sleep 300; done
exec 8> outputs/cvpr27/.train.lock
flock 8
say "LingBot FD-term ablation (ctx_only, real_only) start"
T=outputs/cvpr27/train_lingbot
run() {  # variant gpus port
  GPUS=$2 PORT=$3 bash experiments/cvpr27/lingbot/train_lingbot.sh $1 > /dev/null 2>&1
  if [ -f $T/$1/last.pt ]; then
    PYTHONPATH=. /cpfs01/xuehan/envs/wanff/bin/python -m lingbot_ff.export $T/$1/last.pt $T/$1/export > /dev/null 2>&1
    say "train lingbot $1 done"
    GPUS=$2 bash experiments/cvpr27/lingbot/gen_sekai.sh sekai_$1 $T/$1/export && say "lingbot $1 Sekai rollouts and drift done"
  else
    say "train lingbot $1 FAILED"
  fi
}
run ctx_only 0,1 29691 &
run real_only 2,3 29692 &
wait
flock -u 8
say "LingBot FD-term ablation done"
