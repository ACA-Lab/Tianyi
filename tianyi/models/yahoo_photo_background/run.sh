#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-yahoo-background bash -ec '
    CUDA_VISIBLE_DEVICES="" python -m tianyi.models.yahoo_photo_background.prepare "$@"
    exec python -m tianyi.models.yahoo_photo_background.infer "$@"
' bash "$@"
