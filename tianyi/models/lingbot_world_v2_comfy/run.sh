#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lingbot-world-v2-comfy python -m tianyi.models.lingbot_world_v2_comfy.infer "$@"
