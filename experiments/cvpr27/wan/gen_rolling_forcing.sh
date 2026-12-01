#!/usr/bin/env bash
# Table 3: Rolling Forcing (TencentARC) with its own rolling-window sampler and default config.
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/wan/gen_rolling_forcing.sh <latents>
# Results: outputs/cvpr27/wan_t2v/<TAG or rolling_forcing>/<latents>lat/{videos/<prompt idx>-0_ema.mp4,gen.log}
set -euo pipefail
LAT=$1
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
ROOT=$(pwd)
REPO=${RF_ROOT:-$ROOT/../wan/baselines/RollingForcing}
CKPT=$ROOT/wan_models/RollingForcing/checkpoints/rolling_forcing_dmd.pt
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }
OUT=$ROOT/outputs/cvpr27/wan_t2v/${TAG:-rolling_forcing}/${LAT}lat
mkdir -p "$OUT/videos"
PY=${WAN_PY:-/cpfs01/xuehan/envs/wanff/bin/python}
cd "$REPO"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=$REPO $PY -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-29631} \
  inference.py --config_path configs/rolling_forcing_dmd.yaml --checkpoint_path "$CKPT" \
  --data_path "${PROMPTS:-$ROOT/assets/eval_splits/moviegen_64_extended.txt}" \
  --output_folder "$OUT/videos" --num_output_frames "$LAT" --use_ema --save_with_index \
  2>&1 | grep --line-buffered -v -i "warn\|NCCL INFO" | tee -a "$OUT/gen.log"
