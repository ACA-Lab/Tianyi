#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen2vl-flux -m tianyi.platforms.MLU_590.qwen2vl_flux.infer "$@"
