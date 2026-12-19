#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/stepvideo-ti2v:/opt/tianyi/stepvideo-ti2v/deps:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/imgedit-judge
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stepvideo_ti2v.infer "$@"
