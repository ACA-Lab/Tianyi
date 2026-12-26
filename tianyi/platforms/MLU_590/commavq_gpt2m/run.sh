#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --commavq -m tianyi.platforms.MLU_590.commavq_gpt2m.infer "$@"
