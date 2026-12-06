#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --deepfloyd-if -m tianyi.platforms.MLU_590.deepfloyd_if_ii_m_v1.infer "$@"
