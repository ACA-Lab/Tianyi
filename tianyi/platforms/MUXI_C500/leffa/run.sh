#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/leffa/source:/opt/tianyi/leffa/densepose:/opt/tianyi/leffa/deps:/opt/tianyi/av-17.1:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.leffa.infer "$@"
