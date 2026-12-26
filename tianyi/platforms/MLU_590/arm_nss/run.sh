#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --arm-nss -m tianyi.platforms.MLU_590.arm_nss.infer "$@"
