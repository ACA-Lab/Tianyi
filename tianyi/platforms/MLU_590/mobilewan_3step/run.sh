#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mobilewan -m tianyi.platforms.MLU_590.mobilewan_3step.infer "$@"
