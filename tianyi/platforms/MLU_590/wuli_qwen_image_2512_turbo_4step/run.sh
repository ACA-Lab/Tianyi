#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wuli-qwen -m tianyi.platforms.MLU_590.wuli_qwen_image_2512_turbo_4step.infer "$@"
