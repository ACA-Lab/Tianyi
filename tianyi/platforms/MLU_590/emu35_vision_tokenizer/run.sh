#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --emu35-vision-tokenizer -m tianyi.platforms.MLU_590.emu35_vision_tokenizer.infer "$@"
