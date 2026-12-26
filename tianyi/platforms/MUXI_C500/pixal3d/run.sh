#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pixal3d:/opt/tianyi/pixal3d/naf:/opt/tianyi/pixal3d/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/trellis2/deps:/opt/tianyi/humo/deps
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec "$root/scripts/run_muxic500.sh" -m evaluation.gso_pixal3d.evaluate_MUXIC500 "$@"
fi
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pixal3d.infer "$@"
