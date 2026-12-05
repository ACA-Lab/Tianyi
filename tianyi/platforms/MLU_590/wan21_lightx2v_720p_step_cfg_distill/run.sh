#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-gguf -m tianyi.platforms.MLU_590.wan21_lightx2v_720p_step_cfg_distill.infer "$@"
