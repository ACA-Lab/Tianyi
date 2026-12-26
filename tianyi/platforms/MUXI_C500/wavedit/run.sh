#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
wavedit=/opt/tianyi/wavedit
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=$wavedit:$wavedit/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wavedit.infer "$@"
