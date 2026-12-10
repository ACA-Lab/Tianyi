#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --animatelcm-i2v -m tianyi.platforms.MLU_590.animatelcm_i2v.infer "$@"
