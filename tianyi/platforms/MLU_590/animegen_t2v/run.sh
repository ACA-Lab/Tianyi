#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --animegen -m tianyi.platforms.MLU_590.animegen_t2v.infer "$@"
