#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lingbot-comfy python -m tianyi.models.lingbot_30b_a3b_gguf.infer "$@"
