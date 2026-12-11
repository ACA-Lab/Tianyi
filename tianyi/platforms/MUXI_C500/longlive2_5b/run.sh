#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/longlive2:/opt/tianyi/longlive2/deps:/opt/tianyi/av-17.1:/opt/tianyi/comfyui
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.longlive2_5b.infer "$@"
