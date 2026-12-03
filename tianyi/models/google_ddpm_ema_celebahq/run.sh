#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/google_ddpm_ema_celebahq
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.google_ddpm_ema_celebahq.infer "$@"
