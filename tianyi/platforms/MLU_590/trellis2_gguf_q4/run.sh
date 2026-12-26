#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --trellis2-gguf -m tianyi.models.trellis2_gguf_q4.infer "$@"
