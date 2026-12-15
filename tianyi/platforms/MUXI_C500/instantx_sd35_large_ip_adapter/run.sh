#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sd35-ipa:/opt/tianyi/peft-0.19:/opt/tianyi/diffusers-0.39-stock
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.instantx_sd35_large_ip_adapter.infer "$@"
