#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/svg-t2i:/opt/tianyi/svg-t2i/dinov3:/opt/tianyi/svg-t2i/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.svg_t2i.infer "$@"
