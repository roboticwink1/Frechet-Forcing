#!/usr/bin/env bash
# Fill GPUs that free up (e.g. another user's job ends) with the DROID Table 1 evaluations,
# one single-GPU droid_paper_eval.sh per spare GPU, so the queue later finds them done
# (droid_train_eval.sh waits for a running elastic tag instead of duplicating it).
# A GPU counts as spare when it has >= NEED_GB free on two checks in a row; the margin over
# the ~25 GB an evaluation needs is headroom for the Wan training that shares the GPU.
# Usage: bash experiments/cvpr27/droid_elastic_eval.sh <tag>=<checkpoint> ...
#   DOMAIN=sekai runs sekai_paper_eval.sh into outputs/cvpr27/paper_sekai instead
# Log: outputs/cvpr27/gpu_watch.log
set -uo pipefail
LOG=outputs/cvpr27/gpu_watch.log
NEED_GB=${NEED_GB:-50}
DOMAIN=${DOMAIN:-droid}
ROOT=outputs/cvpr27/paper_$DOMAIN
say() { echo "$(date '+%m-%d %H:%M') [$DOMAIN-elastic] $*" >> "$LOG"; }
declare -A seen busy

pending() {  # first job neither done nor running
  for job in "$@"; do
    local out=$ROOT/${job%%=*}
    [ -f $out/results.json ] && continue
    [ -f $out/.elastic.pid ] && kill -0 "$(cat $out/.elastic.pid)" 2>/dev/null && continue
    echo "$job"; return
  done
}

say "start: ${*%%=*} (need ${NEED_GB} GB free)"
while :; do
  left=0
  for job in "$@"; do [ -f $ROOT/${job%%=*}/results.json ] || left=1; done
  [ $left = 0 ] && { say "all done"; exit 0; }
  while IFS=, read -r g used total; do
    g=$(echo $g); free=$(( (${total% MiB} - ${used% MiB}) / 1024 ))
    if [ -n "${busy[$g]:-}" ] && kill -0 "${busy[$g]}" 2>/dev/null; then continue; fi
    unset "busy[$g]"
    if [ $free -ge $NEED_GB ]; then seen[$g]=$(( ${seen[$g]:-0} + 1 )); else seen[$g]=0; fi
    [ "${seen[$g]}" -ge 2 ] || continue
    job=$(pending "$@"); [ -n "$job" ] || continue
    tag=${job%%=*}; mkdir -p $ROOT/$tag
    GPUS=$g PORT=$((29530 + g + ${#DOMAIN})) nohup bash experiments/cvpr27/${DOMAIN}_paper_eval.sh "$tag" "${job#*=}" > /dev/null 2>&1 < /dev/null &
    echo $! > $ROOT/$tag/.elastic.pid
    busy[$g]=$!; seen[$g]=0
    say "gpu$g free=${free}GB -> eval $tag (pid $!)"
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader)
  sleep 120
done
