#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/nunchaku:/opt/klein0370:/opt/sdxs
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.quantfunc_nunchaku_qwen_image_edit_2511.infer "$@"
