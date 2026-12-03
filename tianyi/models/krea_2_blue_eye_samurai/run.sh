#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-krea2-ostris-039 python -m tianyi.models.krea_2_blue_eye_samurai.infer "$@"
