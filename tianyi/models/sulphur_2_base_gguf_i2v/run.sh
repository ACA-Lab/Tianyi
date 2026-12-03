#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-sulphur-i2v python -m tianyi.models.sulphur_2_base_gguf_i2v.infer "$@"
