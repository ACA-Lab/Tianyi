#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sana-1024 -m tianyi.platforms.MLU_590.sana_1600m_1024.infer "$@"
