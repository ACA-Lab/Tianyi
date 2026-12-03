#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-tuneavideo-018 python -m tianyi.models.tuneavideo_redshift_man_skiing.infer "$@"
