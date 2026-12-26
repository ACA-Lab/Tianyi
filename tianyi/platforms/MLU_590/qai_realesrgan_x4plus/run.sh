#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qai-realesrgan -m tianyi.platforms.MLU_590.qai_realesrgan_x4plus.infer "$@"
