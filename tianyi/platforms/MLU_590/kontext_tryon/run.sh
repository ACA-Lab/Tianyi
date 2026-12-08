#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kontext-tryon \
    /workspace/tianyi/models/kontext_tryon/runtime.sh --mlu590 "$@"
