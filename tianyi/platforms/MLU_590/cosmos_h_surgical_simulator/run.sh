#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cosmos-h-surgical -m tianyi.platforms.MLU_590.cosmos_h_surgical_simulator.infer "$@"
