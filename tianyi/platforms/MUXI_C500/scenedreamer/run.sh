#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
scene=/opt/tianyi/scenedreamer
export TIANYI_MUXI_PYTHONPATH="$scene:$scene/deps:$scene/gridencoder:$scene/imaginaire/model_utils/gancraft/voxlib:$scene/imaginaire/third_party/upfirdn2d:$scene/imaginaire/third_party/bias_act:/opt/tianyi/hairfastgan/deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.scenedreamer.infer "$@"
