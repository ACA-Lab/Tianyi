#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-039-451 -m tianyi.platforms.MLU_590.expression_control.infer "$@"
