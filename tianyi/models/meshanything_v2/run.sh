#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-meshanythingv2 python -m tianyi.models.meshanything_v2.infer "$@"
