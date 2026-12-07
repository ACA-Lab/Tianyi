#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/fast3r:/opt/tianyi/fast3r/deps:/opt/tianyi/da3:/opt/tianyi/wam:/opt/tianyi/clean-fid:/opt/tianyi/michelangelo/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.fast3r.infer "$@"
