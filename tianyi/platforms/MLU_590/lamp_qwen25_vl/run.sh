#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lamp -m tianyi.platforms.MLU_590.lamp_qwen25_vl.infer "$@"
