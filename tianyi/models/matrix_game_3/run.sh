#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-matrix-game-3 python -m tianyi.models.matrix_game_3.infer "$@"
