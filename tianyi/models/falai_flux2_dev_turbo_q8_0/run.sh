#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python -m tianyi.models.falai_flux2_dev_turbo_q8_0.infer "$@"
