#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lama -m tianyi.platforms.MLU_590.lama_onnx.infer "$@"
