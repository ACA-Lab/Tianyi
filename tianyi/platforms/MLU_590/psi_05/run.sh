#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --psi-05 -m tianyi.platforms.MLU_590.psi_05.infer "$@"
