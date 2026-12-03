#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-icedit-moe python -m tianyi.models.icedit_moe_lora.infer "$@"
