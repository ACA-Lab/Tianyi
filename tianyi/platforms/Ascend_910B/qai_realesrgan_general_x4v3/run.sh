#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.qai_realesrgan_general_x4v3.infer "$@"
