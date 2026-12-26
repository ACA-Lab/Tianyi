#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --instruct-pix2pix -m tianyi.platforms.MLU_590.instruct_pix2pix.infer "$@"
