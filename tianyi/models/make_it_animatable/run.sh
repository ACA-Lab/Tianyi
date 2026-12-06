#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-make-it-animatable python -m tianyi.models.make_it_animatable.infer "$@"
