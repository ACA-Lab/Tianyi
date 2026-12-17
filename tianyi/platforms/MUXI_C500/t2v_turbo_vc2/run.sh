#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/hummingbird/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" --bash /workspace/scripts/t2v_turbo_source.sh vc2 \
  python3 -B -m tianyi.platforms.MUXI_C500.t2v_turbo_vc2.infer "$@"
