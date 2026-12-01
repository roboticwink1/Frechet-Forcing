#!/usr/bin/env bash
# Table 3: CausVid (autoregressive 3-step checkpoint) with its long-video script: rollouts of
# 21 latents chained through 3 overlapping latents. Single-process script, so prompts are
# sharded over GPUs.
# Usage: GPUS="0 1 2 3" bash experiments/cvpr27/wan/gen_causvid.sh <num_rollout>
#   each rollout adds 18 latents (72 frames); 14 rollouts ~ 63 s
# Results: outputs/cvpr27/wan_t2v/<TAG or causvid>/<num_rollout>roll/shard<k>/long_video_output_<i>.mp4
#   (prompt index = k + i * num_shards)
set -euo pipefail
ROLL=$1
GPUS=(${GPUS:-0 1 2 3})
ROOT=$(pwd)
REPO=${CAUSVID_ROOT:-$ROOT/../wan/baselines/CausVid}
CKPT_DIR=$ROOT/wan_models/CausVid/autoregressive_checkpoint
[ -f "$CKPT_DIR/model.pt" ] || { echo "missing $CKPT_DIR/model.pt"; exit 1; }
OUT=$ROOT/outputs/cvpr27/wan_t2v/${TAG:-causvid}/${ROLL}roll
PY=${WAN_PY:-/cpfs01/xuehan/envs/wanff/bin/python}
PROMPTS=${PROMPTS:-$ROOT/assets/eval_splits/moviegen_64_extended.txt}
mkdir -p "$OUT"
cd "$REPO"
n=${#GPUS[@]}
for k in $(seq 0 $((n - 1))); do
  mkdir -p "$OUT/shard$k"
  awk -v k=$k -v n=$n '(NR - 1) % n == k' "$PROMPTS" > "$OUT/shard$k/prompts.txt"
  CUDA_VISIBLE_DEVICES=${GPUS[$k]} PYTHONPATH=$REPO $PY minimal_inference/longvideo_autoregressive_inference.py \
    --config_path configs/wan_causal_dmd.yaml --checkpoint_folder "$CKPT_DIR" \
    --prompt_file_path "$OUT/shard$k/prompts.txt" --output_folder "$OUT/shard$k" --num_rollout "$ROLL" \
    > "$OUT/shard$k/gen.log" 2>&1 &
done
wait
