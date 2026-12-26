#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/pid:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35:/opt/tianyi/clean-fid
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.pid_flux_2k.infer "$@"
