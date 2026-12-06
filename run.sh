#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
seed="${1:?Usage: bash run.sh SEED [val|test] [OUTPUT_DIR]}"
split="${2:-test}"
case "$seed" in 42|43|44) ;; *) echo "Expected seed 42, 43 or 44" >&2; exit 2;; esac
case "$split" in val|test) ;; *) echo "Expected val or test" >&2; exit 2;; esac
out="${3:-runs/seed${seed}_${split}}"
if [[ -e "$out" ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" evaluate.py \
    --weights "checkpoints/seed$seed/model_best.pth" \
    --data-path "data/cle_ac_v1/$split" --out-dir "$out"
