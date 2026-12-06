#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
hairfast=/opt/tianyi/hairfastgan
export TIANYI_MUXI_PYTHONPATH="$hairfast:$hairfast/openai-clip:$hairfast/deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hairfastgan.infer "$@"
