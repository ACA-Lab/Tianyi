#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wav2vec2 -m tianyi.platforms.MLU_590.chinese_wav2vec2_base.infer "$@"
