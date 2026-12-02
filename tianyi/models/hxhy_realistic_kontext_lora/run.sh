#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python -m tianyi.models.hxhy_realistic_kontext_lora.infer "$@"
