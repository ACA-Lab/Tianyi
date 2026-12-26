#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-fun-2b-inp -m tianyi.platforms.MLU_590.cogvideox_fun_2b_inp.infer "$@"
