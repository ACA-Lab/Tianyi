#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --t2v-sketch -m tianyi.platforms.MLU_590.t2v_sketch_checkpoint.infer "$@"
