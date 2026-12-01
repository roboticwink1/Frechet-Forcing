#!/usr/bin/env bash
# Sample pose-conditioned rollouts on Sekai with KV-cached AR-diffusion.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/sekai_split/eval/videos}"
POSE_DIR="${POSE_DIR:-data/sekai_split/eval/poses}"
CKPT="${CKPT:-checkpoints/miniworld1b_sekai_frechet_forcing.pt}"
VAE_CKPT="${VAE_CKPT:-checkpoints/Wan2.2_VAE.pth}"
SAMPLE_DIR="${SAMPLE_DIR:-outputs/samples_sekai}"

python3 -m miniworld.sample \
  --dataset sekai \
  --data_root "${DATA_ROOT}" \
  --pose_dir "${POSE_DIR}" \
  --checkpoint "${CKPT}" \
  --vae_checkpoint "${VAE_CKPT}" \
  --sample_dir "${SAMPLE_DIR}" \
  --wm_model 1B --wm_adaln_mode adaln_lora \
  --resize_h 240 --resize_w 320 \
  --total_len 240 \
  --history_len 1 \
  --df_chunk_size 2 \
  --df_ardiff_step 1 \
  --num_sampling_steps 8 \
  --cfg_scale 1.0 \
  --stream_max_cache_chunks 24 \
  --stream_inflight_chunks 8 \
  --stream_sink_size 1 \
  "$@"
