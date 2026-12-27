#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/midi-3d:/opt/sd1:/opt/sd15:/opt/tianyi/imm:/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.midi_3d.infer "$@"
