#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lumina-next-sft -m tianyi.platforms.MLU_590.lumina_next_sft.infer "$@"
