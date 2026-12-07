#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffree:/opt/tianyi/diffree/stable_diffusion:/opt/tianyi/diffree/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.diffree.infer "$@"
