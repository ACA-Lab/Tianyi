#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideox039 env PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56 python -m tianyi.models.qwen_edit_2511_hyper_realistic_portrait.infer "$@"
