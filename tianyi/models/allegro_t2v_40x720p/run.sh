#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-allegro-caption python -m tianyi.models.allegro_t2v_40x720p.infer "$@"
