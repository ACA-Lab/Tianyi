#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/flashdreams
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH="$source_dir/flashdreams:$source_dir/integrations_v2:$source_dir/deps:/opt/tianyi/transformers-4.57"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.omnidreams.infer "$@"
