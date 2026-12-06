#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --apisr -m tianyi.platforms.MLU_590.apisr_grl_gan_x4_onnx.infer "$@"
