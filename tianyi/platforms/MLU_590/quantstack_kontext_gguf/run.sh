#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-quantstack-no-tf32 -m tianyi.platforms.MLU_590.quantstack_kontext_gguf.infer "$@"
