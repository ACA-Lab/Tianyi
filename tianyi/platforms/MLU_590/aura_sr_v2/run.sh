#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --aura-sr -m tianyi.platforms.MLU_590.aura_sr_v2.infer "$@"
