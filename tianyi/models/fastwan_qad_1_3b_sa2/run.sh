#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-fastwan-full env OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m tianyi.models.fastwan_qad_1_3b_sa2.infer "$@"
