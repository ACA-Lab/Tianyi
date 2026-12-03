#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lightx-causal python -m tianyi.models.lightx2v_wan21_causvid.infer "$@"
