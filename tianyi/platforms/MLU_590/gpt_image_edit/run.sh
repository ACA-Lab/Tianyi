#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --gpt-image-edit -m tianyi.platforms.MLU_590.gpt_image_edit.infer "$@"
