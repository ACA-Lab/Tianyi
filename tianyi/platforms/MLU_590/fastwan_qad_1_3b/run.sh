#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fastwan-qad-taehv -m tianyi.platforms.MLU_590.fastwan_qad_1_3b.infer "$@"
