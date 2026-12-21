#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/3dtopia-stage1/deps:/opt/tianyi/3dtopia-xl:/opt/tianyi/hairfastgan/openai-clip
export TIANYI_MUXI_OMP_NUM_THREADS=12
unset PYTORCH_ENABLE_SAME_RAND_A100

module=tianyi.platforms.MUXI_C500.three_d_topia.infer
"$root/scripts/run_muxic500.sh" -m "$module" --phase diffuse "$@"
exec "$root/scripts/run_muxic500.sh" --cpu -m "$module" --phase render "$@"
