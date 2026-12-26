#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/videox-fun:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/httpx-0.28:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cogvideox_fun_2b_inp.infer "$@"
