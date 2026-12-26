#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imgedit-fa2 -m tianyi.platforms.MLU_590.kandinsky_2_1_img2img.infer "$@"
