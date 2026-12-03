#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lightx-distill python -m tianyi.models.lightx2v_wan21_cfg_distill.infer "$@"
