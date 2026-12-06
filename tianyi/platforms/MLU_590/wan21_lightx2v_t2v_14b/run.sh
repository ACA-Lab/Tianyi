#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lightx2v-wan-t2v -m tianyi.platforms.MLU_590.wan21_lightx2v_t2v_14b.infer "$@"
