#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ort1192 python -m tianyi.models.apisr_grl_gan_x4_onnx.infer "$@"
