#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/raena-comfy:/opt/tianyi/raena-comfy/custom_nodes:/opt/tianyi/raena-comfy/deps:/opt/comfy-qwen:/opt/comfy:/opt/sd1:/opt/sd15:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.raena_qwen_image.infer "$@"
