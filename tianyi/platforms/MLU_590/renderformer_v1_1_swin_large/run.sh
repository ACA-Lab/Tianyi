#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --renderformer -m tianyi.platforms.MLU_590.renderformer_v1_1_swin_large.infer "$@"
