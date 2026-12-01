#!/usr/bin/env bash
# Table 3: text-to-video rollouts with the LongLive streaming sampler (local attention 12,
# attention sink 3, block-relative RoPE), shared by every method built on Self Forcing so
# that only the weights differ.
#
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/wan/gen_streaming.sh <method> <latents> [checkpoint] [lora]
#   method   self_forcing | longlive | sf_ff | sf_fm_only
#   latents  21 (5 s), 240 (60 s), 960 (240 s); a multiple of 3
# Results: outputs/cvpr27/wan_t2v/<TAG or method>/<latents>lat/{config.yaml,videos/,gen.log}
set -euo pipefail
METHOD=$1; LAT=$2; CKPT=${3:-}; LORA=${4:-}
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
ROOT=$(pwd)
LONGLIVE=${LONGLIVE_ROOT:-$ROOT/../wan/baselines/LongLive/LongLive1.0}
W=$ROOT/wan_models
case $METHOD in
  self_forcing) CKPT=${CKPT:-$W/Self-Forcing/checkpoints/self_forcing_dmd.pt}; EMA=true ;;
  longlive)     CKPT=${CKPT:-$W/LongLive-1.3B/models/longlive_base.pt}; LORA=${LORA:-$W/LongLive-1.3B/models/lora.pt}; EMA=false ;;
  *)            EMA=true ;;
esac
# Without a checkpoint the wrapper silently samples the raw Wan2.1 weights (pure noise in 4 steps).
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then echo "no checkpoint for method $METHOD: '$CKPT'"; exit 1; fi
if [ -n "$LORA" ] && [ ! -f "$LORA" ]; then echo "missing LoRA checkpoint '$LORA'"; exit 1; fi
OUT=outputs/cvpr27/wan_t2v/${TAG:-$METHOD}/${LAT}lat
mkdir -p "$OUT/videos"
{
cat <<YAML
denoising_step_list: [1000, 750, 500, 250]
warp_denoising_step: true
num_frame_per_block: 3
model_name: Wan2.1-T2V-1.3B
model_kwargs:
  local_attn_size: ${LOCAL_ATTN:-12}
  timestep_shift: 5.0
  sink_size: ${SINK:-3}
  use_infinite_attention: ${INFINITE:-true}
data_path: ${PROMPTS:-$ROOT/assets/eval_splits/moviegen_64_extended.txt}
output_folder: $ROOT/$OUT/videos
inference_iter: -1
num_output_frames: $LAT
use_ema: $EMA
seed: 0
num_samples: 1
save_with_index: true
global_sink: true
context_noise: 0
generator_ckpt: $CKPT
YAML
if [ -n "$LORA" ]; then
cat <<YAML
lora_ckpt: $LORA
adapter:
  type: lora
  rank: 256
  alpha: 256
  dropout: 0.0
  dtype: bfloat16
  verbose: false
YAML
fi
} > "$OUT/config.yaml"
# CONFIG_ONLY=1: write the config and exit (for opportunistic workers, see experiments/cvpr27/gpu_watch.py)
if [ "${CONFIG_ONLY:-0}" = 1 ]; then echo "$OUT/config.yaml"; exit 0; fi
PY=${WAN_PY:-/cpfs01/xuehan/envs/wanff/bin/python}
# wan_ff.generate: per-prompt seeds (identical noise for every method and GPU count) and
# skip-existing (a run can be paused and resumed). Same sampler as LongLive's inference.py.
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=$ROOT:$LONGLIVE $PY -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-29621} \
  -m wan_ff.generate --config "$OUT/config.yaml" --out "$OUT/videos" \
  --prompts "${PROMPTS:-$ROOT/assets/eval_splits/moviegen_64_extended.txt}" \
  2>&1 | grep --line-buffered -v -i "warn\|NCCL INFO" | tee -a "$OUT/gen.log"
