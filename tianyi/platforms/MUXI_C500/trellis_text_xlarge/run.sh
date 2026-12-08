#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/trellis-muxic500:/opt/tianyi/triposg/deps:/opt/tianyi/trellis-muxic500/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.trellis_text_xlarge.infer "$@"
