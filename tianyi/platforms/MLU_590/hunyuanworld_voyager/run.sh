#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuanworld-voyager -m tianyi.platforms.MLU_590.hunyuanworld_voyager.infer "$@"
