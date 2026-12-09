#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --alice-t2v -m tianyi.platforms.MLU_590.alice_t2v_14b_moe.infer "$@"
