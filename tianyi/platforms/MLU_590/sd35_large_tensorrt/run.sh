#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd35-large-onnx -m tianyi.platforms.MLU_590.sd35_large_tensorrt.infer "$@"
