#!/usr/bin/env bash
# Author Sekai protocol (the LingBot main-table evaluation) for the appendix FD-term ablation:
# ctx_only and real_only from ablation_after.sh. Runs after the 0.5B queue releases the lock.
# Log: outputs/cvpr27/wan_pipeline.log; results: outputs/cvpr27/paper_sekai/lingbot_<tag>/
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
D=outputs/cvpr27/droid_pipeline.log
AFTER=${AFTER:-0.5B queue finished}  # log line in $D that releases this run
count() { local n; n=$(grep -c "$AFTER" $D 2>/dev/null); echo ${n:-0}; }
seen=$(count)
until [ $(count) -gt $seen ]; do sleep 300; done
exec 8> outputs/cvpr27/.train.lock
flock 8
T=outputs/cvpr27/train_lingbot
G=outputs/cvpr27/lingbot/paper_sekai
PY=/cpfs01/xuehan/envs/wanff/bin/python
say "LingBot FD-term protocol start (ctx_only, real_only)"
for tag in ctx_only real_only; do
  mkdir -p $G/$tag
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. $PY -m lingbot_ff.gen_paper_sekai --ckpt $T/$tag/export --out $G/$tag \
      --shard $s --num_shards 4 > $G/$tag/gen_$s.log 2>&1 &
  done
  wait
  if [ $(ls $G/$tag/clip*.mp4 2>/dev/null | wc -l) -eq 160 ]; then
    GPUS=0,1,2,3 PORT=29543 bash experiments/cvpr27/sekai_paper_eval.sh lingbot_$tag $G/$tag \
      && say "LingBot Sekai protocol $tag done" || say "LingBot Sekai protocol $tag metrics FAILED"
  else
    say "LingBot Sekai protocol $tag generation FAILED"
  fi
done
flock -u 8
say "LingBot FD-term protocol finished"
