#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx2v-wan-dmd2:/opt/tianyi/lightx2v:/opt/tianyi/diffusers-0.37:/opt/tianyi/peft-0.19
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_t2v_lightx2v_distill.infer "$@"
