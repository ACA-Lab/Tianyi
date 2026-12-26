#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-kv -m tianyi.platforms.MLU_590.general_remover_kontext_lora.infer "$@"
