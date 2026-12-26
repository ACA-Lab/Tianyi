#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
# Use MACA's A100-compatible random stream for VAE sampling and denoising.
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/animatelcm:/opt/tianyi/fancyvideo-i2v/deps:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.animatelcm_i2v.infer "$@"
