#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --trellis-text -m tianyi.platforms.MLU_590.trellis_text_xlarge.infer "$@"
