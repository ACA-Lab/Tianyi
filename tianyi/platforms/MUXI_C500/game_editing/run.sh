#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/game-editing:/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57:/opt/tianyi/lightx2v
export TIANYI_MUXI_SHM_SIZE=16g
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.game_editing.infer "$@"
