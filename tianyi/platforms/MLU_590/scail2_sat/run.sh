#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --scail2-sat -m tianyi.platforms.MLU_590.scail2_sat.infer "$@"
