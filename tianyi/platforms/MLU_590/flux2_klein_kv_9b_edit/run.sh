#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-kv -m tianyi.platforms.MLU_590.flux2_klein_kv_9b_edit.infer "$@"
