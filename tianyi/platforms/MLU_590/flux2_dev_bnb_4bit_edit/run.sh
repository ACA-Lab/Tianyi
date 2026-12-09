#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-bnb -m tianyi.platforms.MLU_590.flux2_dev_bnb_4bit_edit.infer "$@"
