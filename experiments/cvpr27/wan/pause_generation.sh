#!/usr/bin/env bash
# Stop all seeded Wan generation workers (they resume from finished videos when restarted).
# Matches on argv fields, never on the full command line, so the calling shell is never hit.
ps -u "$USER" -o pid=,args= | awk '($2 ~ /python/ && $3=="-m" && $4=="wan_ff.generate") ||
  ($2 ~ /python/ && $3=="-m" && $4=="torch.distributed.run" && /wan_ff.generate/) ||
  ($2=="bash" && $3=="experiments/cvpr27/wan/gen_streaming.sh") {print $1}' | xargs -r kill
