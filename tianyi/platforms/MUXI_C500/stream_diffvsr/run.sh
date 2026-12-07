#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/stream-diffvsr:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.stream_diffvsr.infer "$@"
