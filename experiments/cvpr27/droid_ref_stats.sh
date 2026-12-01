#!/usr/bin/env bash
# Reference statistics for L_ctx and L_real on DROID (training split, episodes < 55000).
#   latent: 4,000 clips x 16 latents (the span of the K=8 gradient-carrying chunks), clip-centred
#   DINOv2: 800 clips x 96 latents, every non-overlapping 4+1-chunk window decoded through the VAE
# Results: stats/droid_train_latent_ms_w2_d2_centred.npz, stats/droid_train_dinov2_b14.npz
set -euo pipefail
export PYTHONPATH=.
GPU_A=${GPU_A:-2}; GPU_B=${GPU_B:-3}
mkdir -p stats/cache logs/cvpr27
(
  CUDA_VISIBLE_DEVICES=$GPU_A python scripts/cache_real_latents.py --dataset droid --data_root data/droid \
    --episode_below 55000 --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
    --output stats/cache/droid_train_16lat_4000.pt --clips 4000 --latent_frames 16 --seed 0
  python scripts/latent_fd_ref_stats.py --latents stats/cache/droid_train_16lat_4000.pt \
    --output stats/droid_train_latent_ms_w2_d2_centred.npz --window 2 --stride 1 --drop_first 2 --centred
) > logs/cvpr27/ref_stats_latent.log 2>&1 &
(
  CUDA_VISIBLE_DEVICES=$GPU_B python scripts/cache_real_latents.py --dataset droid --data_root data/droid \
    --episode_below 55000 --vae_checkpoint checkpoints/Wan2.2_VAE.pth \
    --output stats/cache/droid_train_96lat_800.pt --clips 800 --latent_frames 96 --seed 1
  CUDA_VISIBLE_DEVICES=$GPU_B python scripts/pixel_fd_ref_from_latents.py --latents stats/cache/droid_train_96lat_800.pt \
    --vae_checkpoint checkpoints/Wan2.2_VAE.pth --space dinov2_b14 --weights weights/dinov2_vitb14_pretrain.pth \
    --decode_chunks 4 --frame_stride 2 --all_windows --output stats/droid_train_dinov2_b14.npz
) > logs/cvpr27/ref_stats_dino.log 2>&1 &
wait
