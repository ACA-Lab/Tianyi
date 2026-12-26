#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --motionpro -m tianyi.platforms.MLU_590.motionpro.infer "$@"
