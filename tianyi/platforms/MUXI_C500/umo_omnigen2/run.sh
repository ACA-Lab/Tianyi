#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/umo:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.umo_omnigen2.infer "$@"
