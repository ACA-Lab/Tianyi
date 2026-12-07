#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-klein-base-lora python -m tianyi.models.klein_object_remove_lora.infer "$@"
