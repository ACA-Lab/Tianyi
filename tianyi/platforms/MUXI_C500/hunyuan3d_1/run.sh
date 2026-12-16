#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hunyuan3d1:/opt/tianyi/hunyuan3d1/deps:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/openlrm/deps:/opt/tianyi/triposf/deps:/opt/tianyi/triplanegaussian/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hunyuan3d_1.infer "$@"
