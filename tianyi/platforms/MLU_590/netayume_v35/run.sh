#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-netayume -m tianyi.platforms.MLU_590.netayume_v35.infer "$@"
