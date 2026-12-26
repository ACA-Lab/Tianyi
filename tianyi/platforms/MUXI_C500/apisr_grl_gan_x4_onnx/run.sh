#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.apisr_grl_gan_x4_onnx.infer "$@"
