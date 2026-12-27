#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/lightx-distill:/opt/sd1:/opt/wan:/opt/peft017:/opt/insightface:/opt/pixart:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export VIDEOX_ATTENTION_TYPE=SDPA XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1
exec python -m tianyi.models.lightx2v_wan21_cfg_distill.infer "$@"' bash "$@"
