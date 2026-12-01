#!/usr/bin/env bash
# Post-training of Self Forcing (Wan2.1-T2V-1.3B) for Table 3.
# Usage: GPUS=0,1,2,3 bash experiments/cvpr27/wan/train_sf.sh <variant> [extra args]
#   ff       Fréchet Forcing (L_anc + L_ctx + L_real)
#   fm_only  generative anchoring only: same clips, history and schedule, no FD terms
#   ff_v2    ff with 15-60 s training rollouts (the anchored history is unchanged, so fm_only
#            remains its control)
#   ode_ff       FF from Self Forcing's ODE initialisation (ode_init.pt), i.e. in place of its DMD
#                stage, with the recipe brought closer to MiniWorld: 15-60 s rollouts, L_ctx on the
#                last 3 blocks, L_real on the last $DECODE latents (no FD weight ramp, as the paper recipe)
#   ode_fm_only  its generative-anchoring-only control (same init, history and schedule)
#   sf_ff_long   the ode_ff recipe from the Self Forcing weights: FF as the long-horizon stage after DMD
#   sf_fm_long   its generative-anchoring-only control
# Recipe deviations from MiniWorld (memory on shared GPUs; report as such): one clip per GPU,
# L_ctx on the last block, L_real on the last latent. See wan_ff/train.py.
# Results: outputs/cvpr27/train_wan/<variant>/{last.pt,step_*.pt,metrics.jsonl,train.log}
set -euo pipefail
VARIANT=$1; shift
GPUS=${GPUS:-0,1,2,3}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
K=${GRAD_BLOCKS:-1}
OUT=${OUT:-outputs/cvpr27/train_wan/$VARIANT}
INIT=wan_models/Self-Forcing/checkpoints/self_forcing_dmd.pt
ODE=wan_models/Self-Forcing/checkpoints/ode_init.pt
case $VARIANT in
  ff)      TERMS=(--latent_stats stats/wan_openvid_k${K}_latent_ms_w2_centred.npz
                  --dino_stats stats/wan_openvid_k${K}_dinov2_b14.npz) ;;
  fm_only) TERMS=() ;;
  # v2: rollouts of 20-80 blocks (15-60 s), the horizons where Self Forcing drifts; the
  # 42-latent clips cannot centre L_ctx there, so it is centred on the scored blocks
  ff_v2)   TERMS=(--latent_stats stats/wan_openvid_k${K}_latent_ms_w2_centred.npz
                  --dino_stats stats/wan_openvid_k${K}_dinov2_b14.npz
                  --roll_blocks 80 --roll_blocks_min 20 --centre_on self --anchor_max_blocks 14) ;;
  ode_ff)  INIT=$ODE
           TERMS=(--latent_stats stats/wan_openvid_k3_latent_ms_w2_centred.npz
                  --dino_stats stats/wan_openvid_k1_dinov2_b14.npz --grad_blocks 3 --decode_latents ${DECODE:-4}
                  --roll_blocks 80 --roll_blocks_min 20 --centre_on self --anchor_max_blocks 14) ;;
  ode_fm_only) INIT=$ODE; TERMS=() ;;
  # FF as the long-horizon stage after Self Forcing's DMD (cf. LongLive's long tuning, which keeps
  # the 14B teacher): the ode_ff recipe from the Self Forcing weights
  sf_ff_long) TERMS=(--latent_stats stats/wan_openvid_k3_latent_ms_w2_centred.npz
                  --dino_stats stats/wan_openvid_k1_dinov2_b14.npz --grad_blocks 3 --decode_latents ${DECODE:-4}
                  --roll_blocks 80 --roll_blocks_min 20 --centre_on self --anchor_max_blocks 14) ;;
  sf_fm_long) TERMS=(--anchor_max_blocks 14) ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /cpfs01/xuehan/envs/wanff/bin/python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-29681} \
  -m wan_ff.train --data ../wan/data/openvid_cache/train \
  --init "$INIT" --out "$OUT" \
  --grad_blocks $K --decode_warm 2 --decode_latents 1 --batch_size 1 \
  --steps ${STEPS:-600} --save_every ${SAVE_EVERY:-75} "${TERMS[@]}" "$@" 2>&1 | grep --line-buffered -v -i "warn\|NCCL INFO" | tee -a "$OUT/train.log"
