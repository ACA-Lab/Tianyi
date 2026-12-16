#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kandinsky-5 -m tianyi.platforms.MLU_590.kandinsky_5_i2v_lite_5s.infer "$@"
