#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kolors-faceid-plus -m tianyi.platforms.MLU_590.kolors_faceid_plus.infer "$@"
