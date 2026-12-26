#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/joyai-echo:/opt/tianyi/joyai-echo/deps:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.joyai_echo_native.infer "$@"
