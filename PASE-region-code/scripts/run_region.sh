#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export MKL_THREADING_LAYER=SEQUENTIAL
export CUBLAS_WORKSPACE_CONFIG=:4096:8
data="${PASE_EVENT_DATA_DIR:-$PWD/../../data/xtraffic/Contra_Costa}"
exec python -B -u run.py --data-dir "$data" "$@"
