#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --modelscope-damo -m tianyi.platforms.MLU_590.modelscope_damo_t2v_native.infer "$@"
