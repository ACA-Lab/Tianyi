#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cointeract/source:/opt/tianyi/cointeract/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/cinescale/deps:/opt/tianyi/humo/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cointeract.infer "$@"
