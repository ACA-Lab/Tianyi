#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hdm-xut -m tianyi.platforms.MLU_590.hdm_xut_340m_anime.infer "$@"
