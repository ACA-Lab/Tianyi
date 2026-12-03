#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hdm-xut python -m tianyi.models.hdm_xut_340m_anime.infer "$@"
