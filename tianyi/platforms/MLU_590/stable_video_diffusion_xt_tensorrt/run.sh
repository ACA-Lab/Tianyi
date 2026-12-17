#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --svd-xt-onnx -m tianyi.platforms.MLU_590.stable_video_diffusion_xt_tensorrt.infer "$@"
