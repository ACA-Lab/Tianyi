#!/usr/bin/env bash
set -eu
export MCDNN_USE_DETERMINISTIC_ALGO=1

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.picasso_diffusion_1_1.infer "$@"
