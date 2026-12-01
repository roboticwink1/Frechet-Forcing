#!/usr/bin/env bash
# Base Diffusion Forcing pretraining on DROID robot manipulation.
set -euo pipefail

NPROC="${NPROC:-8}"
DATA_ROOT="${DATA_ROOT:-data/droid}"
VAE_CKPT="${VAE_CKPT:-checkpoints/Wan2.2_VAE.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_droid}"

torchrun --nproc_per_node="${NPROC}" -m miniworld.train \
  --dataset droid \
  --data_root "${DATA_ROOT}" \
  --vae_checkpoint "${VAE_CKPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --wm_model 1B --wm_adaln_mode adaln_lora --wm_use_checkpoint \
  --resize_h 240 --resize_w 320 \
  --latent_frames 64 \
  --df_chunk_size 2 --df_ardiff_step 1 --num_sampling_steps 8 \
  --batch_size 1 --lr 1e-4 \
  --max_steps 100000 --log_every 20 --save_every 2000 \
  "$@"
