#!/usr/bin/env bash
# Base Diffusion Forcing pretraining on a mixed pose dataset (RE10K + Sekai) at L=64.
set -euo pipefail

NPROC="${NPROC:-8}"
RE10K_ROOT="${RE10K_ROOT:-data/re10k/videos}"
RE10K_POSES="${RE10K_POSES:-data/re10k/poses}"
SEKAI_ROOT="${SEKAI_ROOT:-data/sekai_split/train/videos}"
SEKAI_POSES="${SEKAI_POSES:-data/sekai_split/train/poses}"
VAE_CKPT="${VAE_CKPT:-checkpoints/Wan2.2_VAE.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train_mix_l64}"

torchrun --nproc_per_node="${NPROC}" -m miniworld.train \
  --dataset mix \
  --data_root "${SEKAI_ROOT}" \
  --pose_dir "${SEKAI_POSES}" \
  --re10k_data_root "${RE10K_ROOT}" \
  --re10k_pose_dir "${RE10K_POSES}" \
  --sekai_data_root "${SEKAI_ROOT}" \
  --sekai_pose_dir "${SEKAI_POSES}" \
  --vae_checkpoint "${VAE_CKPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --wm_model 1B --wm_adaln_mode adaln_lora --wm_use_checkpoint \
  --resize_h 240 --resize_w 320 \
  --latent_frames 64 \
  --df_chunk_size 2 --df_ardiff_step 1 --num_sampling_steps 8 \
  --batch_size 1 --lr 1e-4 \
  --max_steps 100000 --log_every 20 --save_every 2000 \
  "$@"
