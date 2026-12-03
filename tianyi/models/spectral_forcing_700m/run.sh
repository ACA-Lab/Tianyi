#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-spectral-forcing python -m tianyi.models.spectral_forcing_700m.infer "$@"
