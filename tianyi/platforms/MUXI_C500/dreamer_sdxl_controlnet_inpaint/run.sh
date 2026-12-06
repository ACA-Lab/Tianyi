#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_muxic500.sh" -m tianyi.models.dreamer_sdxl_controlnet_inpaint.infer "$@"
