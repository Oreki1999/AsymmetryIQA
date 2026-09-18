#!/usr/bin/env bash

set -euo pipefail
if [ "$#" -lt 2 ]; then
    echo "Usage: bash scripts/dist_train.sh GPUS CONFIG [BasicSR arguments]"
    exit 1
fi
GPUS="$1"
CONFIG="$2"
shift 2
python -m torch.distributed.run --nproc_per_node="$GPUS" --master_port="${PORT:-29500}" \
    basicsr/train.py -opt "$CONFIG" --launcher pytorch "$@"
