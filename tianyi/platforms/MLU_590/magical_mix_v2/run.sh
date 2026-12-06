#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd15-hires -m tianyi.platforms.MLU_590.magical_mix_v2.infer "$@"
