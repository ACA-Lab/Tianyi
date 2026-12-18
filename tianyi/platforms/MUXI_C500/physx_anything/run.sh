#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/physx-anything:/opt/tianyi/physx-omni:/opt/tianyi/transformers-4.51:/opt/tianyi/trellis-muxic500:/opt/tianyi/trellis-muxic500/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.physx_anything.infer "$@"
