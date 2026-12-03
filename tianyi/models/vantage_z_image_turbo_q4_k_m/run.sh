#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lightx2v python3 -m tianyi.models.vantage_z_image_turbo_q4_k_m.infer "$@"
