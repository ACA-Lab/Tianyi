#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hidream-o1-t2i -m tianyi.platforms.MLU_590.hidream_o1_dev_2604.infer "$@"
