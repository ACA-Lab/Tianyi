#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.51:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.shakker_awportrait_z.infer "$@"
