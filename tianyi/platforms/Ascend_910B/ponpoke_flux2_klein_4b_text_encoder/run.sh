#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sdxs:/opt/klein:/opt/tianyi/imm
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ponpoke_flux2_klein_4b_text_encoder.infer "$@"
