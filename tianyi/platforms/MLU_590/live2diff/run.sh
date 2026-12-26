#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --live2diff -m tianyi.platforms.MLU_590.live2diff.infer "$@"
