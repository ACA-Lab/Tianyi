#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dreamx-causal -m tianyi.platforms.MLU_590.dreamx_world_5b.infer "$@"
