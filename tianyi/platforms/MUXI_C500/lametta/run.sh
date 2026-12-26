#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_muxic500.sh"
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
mkdir -p "$outputs"
work=$(mktemp -d "$outputs/lametta.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mounted="/outputs/${work##*/}"
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57 \
    "$runner" -m tianyi.platforms.MUXI_C500.lametta.infer "$mounted" "$@"
if [ -f "$work/config.json" ]; then
    TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57 \
        "$runner" --cpu -m tianyi.platforms.MUXI_C500.lametta.decode "$mounted"
fi
