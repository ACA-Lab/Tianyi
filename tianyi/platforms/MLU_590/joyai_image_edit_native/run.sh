#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --joyai-edit-native -m tianyi.models.joyai_image_edit_native.infer "$@"
