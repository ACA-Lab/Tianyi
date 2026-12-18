#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/skyreels-v3-a2v:/opt/tianyi/skyreels-v3-a2v/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/humo/deps:/opt/tianyi/liveportrait/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v3_a2v.infer "$@"
