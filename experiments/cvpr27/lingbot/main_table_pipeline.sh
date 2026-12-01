#!/usr/bin/env bash
# Main-table runs on LingBot-World 2.0 plus the MiniWorld DMD baseline, all on the authors' Sekai
# protocol (lingbot_ff/gen_paper_sekai.py, then scripts/eval_paper_sekai.py --videos: CLIP-FD, FVD,
# luma, flicker, PSNR, and VGGT yaw following / turn accuracy, the instruction-following metric):
#   A. base, FF with the anchor (ff, v1) and without it (ff_noanc): does dropping L_anc cost
#      camera following?
#   B. FF with an anchor compatible with the 4-step sampler: anchor loss only at the lowest-noise
#      rung (ff_anclow, GPUs 0,1) or weighted 0.01 (ff_anc001, GPUs 2,3)
#   C. baselines: FM-only (trained), Resampling Forcing and DMD self-teacher (GPUs 0,1 / 2,3)
#   D. MiniWorld DMD self-teacher on DROID (Table 1 recipe) and its DROID paper evaluation
# The metrics of one model run while the next one generates. Holds the training lock; Wan
# sf_long is paused (resume.pt) and relaunched at the end. Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
exec 8> outputs/cvpr27/.train.lock
flock 8
T=outputs/cvpr27/train_lingbot
G=outputs/cvpr27/lingbot/paper_sekai
PY=/cpfs01/xuehan/envs/wanff/bin/python
mkdir -p $G
say "main table pipeline start (LingBot Sekai protocol, compatible anchors, rf/dmd, MiniWorld DMD)"

train() {  # variant gpus port
  [ -f $T/$1/export/model.safetensors ] && return
  GPUS=$2 PORT=$3 bash experiments/cvpr27/lingbot/train_lingbot.sh $1 > /dev/null 2>&1
  if [ -f $T/$1/last.pt ]; then
    PYTHONPATH=. $PY -m lingbot_ff.export $T/$1/last.pt $T/$1/export > /dev/null 2>&1
    say "train lingbot $1 done"
  else
    say "train lingbot $1 FAILED"
  fi
}
gen() {  # tag ckpt_dir
  mkdir -p $G/$1
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s PYTHONPATH=. $PY -m lingbot_ff.gen_paper_sekai --ckpt $2 --out $G/$1 \
      --shard $s --num_shards 4 > $G/$1/gen_$s.log 2>&1 &
  done
  wait
  [ $(ls $G/$1/clip*.mp4 2>/dev/null | wc -l) -eq 160 ]
}
SCORE=
protocol() {  # tag:ckpt_dir ...; scoring of each model overlaps the next generation
  for spec in "$@"; do
    tag=${spec%%:*}; ckpt=${spec#*:}
    [ -f outputs/cvpr27/paper_sekai/lingbot_$tag/results.json ] && continue
    ls $ckpt/*.safetensors > /dev/null 2>&1 || { say "LingBot Sekai protocol $tag skipped: no checkpoint"; continue; }
    if gen $tag $ckpt; then
      [ -n "$SCORE" ] && wait $SCORE
      ( GPUS=0,1,2,3 PORT=29543 bash experiments/cvpr27/sekai_paper_eval.sh lingbot_$tag $G/$tag \
          && say "LingBot Sekai protocol $tag done" || say "LingBot Sekai protocol $tag metrics FAILED" ) &
      SCORE=$!
    else
      say "LingBot Sekai protocol $tag generation FAILED"
    fi
  done
  [ -n "$SCORE" ] && wait $SCORE  # training needs the GPUs to itself
  SCORE=
}

protocol base:../lingbot/weights/lingbot-world-v2-1.3b-causal-fast ff:$T/ff/export ff_noanc:$T/ff_noanc/export

train ff_anclow 0,1 29691 &
train ff_anc001 2,3 29692 &
wait
protocol ff_anclow:$T/ff_anclow/export ff_anc001:$T/ff_anc001/export

train rf 0,1 29691 &
train dmd 2,3 29692 &
wait
protocol fm_only:$T/fm_only/export rf:$T/rf/export dmd:$T/dmd/export $(cat $G/extra.txt 2>/dev/null)

PATH=/cpfs01/xuehan/envs/miniworld/bin:$PATH GPUS=0,1,2,3 PORT=29611 bash experiments/cvpr27/train_droid.sh dmd > /dev/null 2>&1
if [ -f outputs/cvpr27/train_droid/dmd/last.pt ]; then
  say "train droid dmd done"
  GPUS=0,1,2,3 bash experiments/cvpr27/droid_paper_eval.sh dmd outputs/cvpr27/train_droid/dmd/last.pt \
    && say "DROID paper eval dmd done" || say "DROID paper eval dmd FAILED"
else
  say "train droid dmd FAILED"
fi

flock -u 8
DROID_AFTER="no_real no_ctx no_anc ff_retrain:ff" setsid nohup bash experiments/cvpr27/wan/sf_long_pipeline.sh > /dev/null 2>&1 < /dev/null &
say "main table pipeline done; Wan sf_long relaunched"
