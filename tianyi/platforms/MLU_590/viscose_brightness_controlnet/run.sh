#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --brightness-controlnet -m tianyi.platforms.MLU_590.viscose_brightness_controlnet.infer "$@"
