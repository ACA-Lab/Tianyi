#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lightx2v-wan-causal -m tianyi.platforms.MLU_590.lightx2v_wan21_causvid.infer "$@"
