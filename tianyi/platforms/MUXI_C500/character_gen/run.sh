#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/character-gen/3D_Stage:/opt/tianyi/character-gen/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.character_gen.infer "$@"
