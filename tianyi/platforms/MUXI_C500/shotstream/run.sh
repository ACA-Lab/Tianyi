#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/shotstream:/opt/tianyi/shotstream/deps:/opt/tianyi/av-17.1:/opt/tianyi/comfyui:/opt/tianyi/lightx2v
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.shotstream.infer "$@"
