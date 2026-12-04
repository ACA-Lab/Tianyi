#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
GPU_ID=${GPU_ID:-0,1} exec "$root/scripts/run_a100.sh" a100-cu124-dreamomni2-gguf python -m tianyi.models.dreamomni2_gguf.infer "$@"
