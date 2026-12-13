#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-convrot -m tianyi.platforms.MLU_590.ltx23_10eros_int8_convrot.infer "$@"
