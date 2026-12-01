#!/usr/bin/env bash
# Fréchet Forcing post-training on Sekai Game Walking (240x320, 8x GPU).
set -euo pipefail

NPROC="${NPROC:-8}"
DATA_ROOT="${DATA_ROOT:-data/sekai_split/train/videos}"
POSE_DIR="${POSE_DIR:-data/sekai_split/train/poses}"
TEACHER_CKPT="${TEACHER_CKPT:-checkpoints/miniworld1b_sekai_base.pt}"
VAE_CKPT="${VAE_CKPT:-checkpoints/Wan2.2_VAE.pth}"
LATENT_FD_STATS="${LATENT_FD_STATS:-stats/sekai_train_latent_ms_w2_d2_centred.npz}"
FD_STATS="${FD_STATS:-stats/sekai_train_dinov2_b14.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/frechet_forcing_sekai}"

torchrun --nproc_per_node="${NPROC}" -m miniworld.posttrain.train_selfroll \
  --dataset sekai \
  --data_root "${DATA_ROOT}" \
  --pose_dir "${POSE_DIR}" \
  --teacher_checkpoint "${TEACHER_CKPT}" \
  --vae_checkpoint "${VAE_CKPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --wm_model 1B --wm_adaln_mode adaln_lora \
  --wm_use_checkpoint \
  --resize_h 240 --resize_w 320 \
  --latent_frames 96 \
  --self_chunks_min 1 --self_chunks_max 40 --sup_chunks 4 \
  --history_mode anchored --anchor_t 0.7 --anchor_steps 4 --anchor_grid ladder --anchor_rollout staircase \
  --gt_history_prob 0.0 --gt_adjacent_chunks 1 \
  --fm_weight 1.0 \
  --latent_fd_stats "${LATENT_FD_STATS}" \
  --latent_fd_weight 1.0 --latent_fd_beta 0.99 \
  --latent_fd_chunks_min 40 --latent_fd_chunks_max 40 \
  --latent_fd_grad_chunks 8 --latent_fd_score_chunks 8 \
  --latent_fd_warmup_batches 16 \
  --fd_stats "${FD_STATS}" \
  --fd_weight 1.0 --fd_beta 0.99 \
  --fd_decode_chunks 4 --fd_frame_stride 2 \
  --fd_warmup_batches 16 \
  --probe_chunks 44 --probe_every 50 --manifold_probe 0 --image_log_every 0 \
  --ladder_steps 8 --ladder_ar_step 1 \
  --stream_inflight_chunks 8 --stream_max_cache_chunks 24 --stream_sink_size 1 \
  --batch_size 1 --lr 1e-6 --lr_warmup_steps 100 \
  --steps 225 --log_every 10 --save_every 75 \
  "$@"
