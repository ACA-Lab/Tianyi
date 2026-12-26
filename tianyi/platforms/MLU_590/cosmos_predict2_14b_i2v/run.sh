#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cosmos-predict2-14b-i2v -m tianyi.platforms.MLU_590.cosmos_predict2_14b_i2v.infer "$@"
