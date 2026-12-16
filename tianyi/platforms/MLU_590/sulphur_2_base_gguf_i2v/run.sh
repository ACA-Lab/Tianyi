#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sulphur-i2v -m tianyi.platforms.MLU_590.sulphur_2_base_gguf_i2v.infer "$@"
