#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-xflux-stsb python -m tianyi.models.xlabs_xflux_text_encoders.infer "$@"
