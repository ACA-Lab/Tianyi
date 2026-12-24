#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cosmos-predict2-2b-i2v -m tianyi.platforms.MLU_590.cosmos_predict2_2b_i2v.infer "$@"
