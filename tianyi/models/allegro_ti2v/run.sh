#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-allegro-native python -m tianyi.models.allegro_ti2v.infer "$@"
