#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 TIANYI_MUXI_PYTHONPATH
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.refcontrol_pose_kontext_lora.infer "$@"
