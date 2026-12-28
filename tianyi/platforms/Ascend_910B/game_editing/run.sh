#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/game-editing:/opt/sd1:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.game_editing.infer "$@"
