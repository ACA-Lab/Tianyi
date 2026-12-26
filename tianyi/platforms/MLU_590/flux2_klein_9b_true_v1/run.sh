#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-flux2-edit-native -m tianyi.platforms.MLU_590.flux2_klein_9b_true_v1.infer "$@"
