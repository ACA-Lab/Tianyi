#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen-controlnet-union -m tianyi.platforms.MLU_590.instantx_qwen_controlnet_union.infer "$@"
