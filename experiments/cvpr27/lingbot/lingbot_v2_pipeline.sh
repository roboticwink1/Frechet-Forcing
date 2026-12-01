#!/usr/bin/env bash
# LingBot-World FF v2: the x0-MSE anchor blurs the distilled 4-step sampler (results 5.1, FM-only
# is the blurriest), so FF without it (ff_noanc, GPUs 0,1) and with it at 0.1 (ff_anc01, GPUs 2,3),
# trained and scored side by side; pauses Wan and relaunches it at the end.
# Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
exec 8> outputs/cvpr27/.train.lock
flock 8
say "LingBot v2 (ff_noanc, ff_anc01) start; Wan paused"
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
run ff_noanc 0,1 29691 &
run ff_anc01 2,3 29692 &
wait
flock -u 8
DROID_AFTER="no_real no_ctx no_anc ff_retrain:ff" setsid nohup bash experiments/cvpr27/wan/sf_long_pipeline.sh > /dev/null 2>&1 < /dev/null &
say "LingBot v2 done; Wan sf_long relaunched"
