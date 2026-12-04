#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kandinsky-5 python -m tianyi.models.kandinsky_5_i2v_lite_5s.infer "$@"
