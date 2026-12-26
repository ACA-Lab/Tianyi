#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --finegrain-placement -m tianyi.platforms.MLU_590.finegrain_product_placement.infer "$@"
