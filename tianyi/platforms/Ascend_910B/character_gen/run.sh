#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/character-gen/3D_Stage:/opt/tianyi/character-gen:/opt/tianyi/wam
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.character_gen.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.character_gen.infer "$@"
