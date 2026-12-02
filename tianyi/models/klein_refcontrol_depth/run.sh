#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-refcontrol-depth bash -ec '
    CUDA_VISIBLE_DEVICES="" python -m tianyi.models.klein_refcontrol_depth._depth "$@"
    exec python -m tianyi.models.klein_refcontrol_depth.infer "$@"
' bash "$@"
