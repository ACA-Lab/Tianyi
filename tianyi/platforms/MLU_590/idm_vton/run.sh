#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --idm-vton -m tianyi.platforms.MLU_590.idm_vton.infer "$@"
