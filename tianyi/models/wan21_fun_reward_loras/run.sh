#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan21-fun-lora python -m tianyi.models.wan21_fun_reward_loras.infer "$@"
