#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pixeldit:/opt/tianyi/pixeldit/t2i:/opt/tianyi/pixeldit-deps:/opt/tianyi/transformers-4.51:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pixeldit_1300m_1024.infer "$@"
