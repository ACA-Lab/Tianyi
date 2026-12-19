#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sana-image -m tianyi.platforms.MLU_590.sana_1600m_512.infer "$@"
