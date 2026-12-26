#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sat3dgen:/opt/tianyi/sat3dgen/deps:/opt/tianyi/transformers-5.8:/opt/tianyi/diffusers-0.35
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sat3dgen.infer "$@"
