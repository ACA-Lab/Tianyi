#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sama -m tianyi.platforms.MLU_590.sama_14b.infer "$@"
