#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-videox-fun python -m tianyi.models.cogvideox_fun_2b_inp.infer "$@"
