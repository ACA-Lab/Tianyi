#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --deepfake-ecg -m tianyi.platforms.MLU_590.deepfake_ecg.infer "$@"
