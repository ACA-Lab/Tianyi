#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pano-erp:/opt/tianyi/transformers-5.8:/opt/tianyi/flux-dev-edit
exec "$root/scripts/run_muxic500.sh" --bash -c 'MKL_CBWR=AVX2 exec python3 -B "$@"' \
    bash -m tianyi.platforms.MUXI_C500.klein_360_erp_outpaint.infer "$@"
