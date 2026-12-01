#!/usr/bin/env bash
# Continuation of main_table_pipeline.sh from its phase C (user, 10-27: Ctrl-World before the
# MiniWorld DMD run). Takes the training lock once the LingBot DMD training (started by the first
# pipeline, which also exports it) releases it, then:
#   C. LingBot Sekai protocol of FM-only, RF, DMD and the extra tags (ff_anclow re-scored)
#   E. Ctrl-World, if outputs/cvpr27/ctrlworld/GO exists (written after the pilot): FF training on
#      4 GPUs alongside the base model's protocol rollouts, then FF's rollouts, then the scores
#   D. MiniWorld DMD self-teacher on DROID and its DROID paper evaluation
# then releases the lock and relaunches Wan sf_long. Log: outputs/cvpr27/wan_pipeline.log
set -uo pipefail
LOG=outputs/cvpr27/wan_pipeline.log
say() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
exec 8> outputs/cvpr27/.train.lock
flock 8
T=outputs/cvpr27/train_lingbot
G=outputs/cvpr27/lingbot/paper_sekai
PY=/cpfs01/xuehan/envs/wanff/bin/python
CW=outputs/cvpr27/ctrlworld/paper_droid
CPY=/cpfs01/xuehan/envs/ctrlworld/bin/python
say "main table pipeline (part 2) start: LingBot protocol C, Ctrl-World, MiniWorld DMD"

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
  [ -n "$SCORE" ] && wait $SCORE
  SCORE=
}
cw_gen() {  # tag ckpt shards_per_gpu
  mkdir -p $CW/$1
  local n=$((4 * $3))
  for s in $(seq 0 $((n - 1))); do
    CUDA_VISIBLE_DEVICES=$((s % 4)) PYTHONPATH=. $CPY -m ctrlworld_ff.gen_droid --ckpt $2 --out $CW/$1 \
      --shard $s --num_shards $n > $CW/$1/gen_$s.log 2>&1 &
  done
  wait
  [ $(ls $CW/$1/ep*.mp4 2>/dev/null | grep -vc tmp) -eq 32 ]
}

protocol fm_only:$T/fm_only/export rf:$T/rf/export dmd:$T/dmd/export $(cat $G/extra.txt 2>/dev/null)

if [ -f outputs/cvpr27/ctrlworld/GO ]; then
  say "Ctrl-World: FF training + base rollouts start"
  mkdir -p $CW/base && cp -n outputs/cvpr27/ctrlworld/base_drift/ep*.{mp4,json} $CW/base/ 2>/dev/null
  ( cw_gen base ../ctrl-world/weights/ctrl-world/checkpoint-10000.pt 1 && say "Ctrl-World base rollouts done" \
      || say "Ctrl-World base rollouts FAILED" ) &
  GPUS=0,1,2,3 PORT=29701 bash experiments/cvpr27/ctrlworld/train_ctrlworld.sh ff > /dev/null 2>&1
  wait
  if [ -f outputs/cvpr27/train_ctrlworld/ff/last.pt ]; then
    say "train ctrlworld ff done"
    cw_gen ff outputs/cvpr27/train_ctrlworld/ff/last.pt 2 && say "Ctrl-World ff rollouts done" || say "Ctrl-World ff rollouts FAILED"
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $CPY scripts/eval_ctrlworld_droid.py --videos base=$CW/base ff=$CW/ff \
      --out_dir $CW/eval > $CW/eval.log 2>&1 && say "Ctrl-World DROID eval done" || say "Ctrl-World DROID eval FAILED"
  else
    say "train ctrlworld ff FAILED"
  fi
else
  say "Ctrl-World skipped (no GO after the pilot)"
fi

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
