#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-text \
    /workspace/tianyi/models/flux_text/runtime.sh --mlu590 "$@"
