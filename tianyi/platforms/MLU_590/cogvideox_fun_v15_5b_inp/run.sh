#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-fun-offload -m tianyi.platforms.MLU_590.cogvideox_fun_v15_5b_inp.infer "$@"
