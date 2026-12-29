#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/unipic:/opt/sd1:/opt/comfy-qwen:/opt/sd15:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export FA_VERSION=auto OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
exec python -m tianyi.platforms.Ascend_910B.unipic2_kontext.infer "$@"' bash "$@"
