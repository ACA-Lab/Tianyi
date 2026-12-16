#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/self-gradient-forcing/deps:/opt/tianyi/memflow/deps:/opt/tianyi/av-17.1:/opt/tianyi/rolling-forcing-deps:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.self_gradient_forcing.infer "$@"
