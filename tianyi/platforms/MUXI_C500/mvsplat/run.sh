#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/mvsplat:/opt/tianyi/mvsplat/deps:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/clean-fid
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mvsplat.infer "$@"
