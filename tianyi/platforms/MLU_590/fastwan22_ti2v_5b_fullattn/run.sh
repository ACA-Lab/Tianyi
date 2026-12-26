#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fastwan-fullattn -m tianyi.platforms.MLU_590.fastwan22_ti2v_5b_fullattn.infer "$@"
