#!/usr/bin/env bash
# LingBot-World rollouts on the 32 Sekai held-out clips (3597 frames, 225 s at 16 fps) with the
# official sampler, then the drift metrics (lingbot_ff/drift_probe.py). One worker per GPU: two
# decoding 3597 frames at once exceed 143 GB.
# Usage: [GPUS=0,1,2,3] bash experiments/cvpr27/lingbot/gen_sekai.sh <tag> <checkpoint dir>
# Results: outputs/cvpr27/lingbot/<tag>/{<clip>.mp4,drift.json,drift.log}
set -uo pipefail
TAG=$1; CKPT=$(realpath "$2")
ROOT=$(pwd)
A=$ROOT/outputs/cvpr27/lingbot/sekai_actions
O=$ROOT/outputs/cvpr27/lingbot/$TAG
W=$ROOT/../lingbot/weights
mkdir -p $O
cd ${LINGBOT_ROOT:-$ROOT/../lingbot/lingbot-world-v2}
IFS=, read -ra G <<< "${GPUS:-0,1,2,3}"
worker() {  # worker index, gpu
  i=0
  for d in $A/*/; do
    s=$(basename $d); i=$((i+1)); [ $(( i % ${#G[@]} )) -eq $1 ] || continue
    [ -f $O/$s.mp4 ] && continue
    CUDA_VISIBLE_DEVICES=$2 /cpfs01/xuehan/envs/wanff/bin/python generate.py --task i2v-1.3B --size "480*832" \
      --ckpt_dir $CKPT --assets_dir $W/lingbot-world-v2-14b-causal-fast \
      --image $d/image.jpg --action_path $d --frame_num 3597 --prompt "$(cat $d/prompt.txt)" \
      --local_attn_size 18 --sink_size 6 --chunk_size 3 --save_file $O/$s.mp4 > $O/$s.log 2>&1
  done
}
for k in ${!G[@]}; do worker $k ${G[$k]} & done
wait
cd $ROOT
CUDA_VISIBLE_DEVICES=${METRIC_GPU:-${G[0]}} PYTHONPATH=. /cpfs01/xuehan/envs/miniworld/bin/python -m lingbot_ff.drift_probe \
  --videos $O --actions $A > $O/drift.log 2>&1
