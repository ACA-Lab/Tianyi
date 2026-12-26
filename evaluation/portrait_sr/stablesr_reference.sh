#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../.." && pwd)
export TIANYI_OUTPUT_DIR="${TIANYI_OUTPUT_DIR:-$root/outputs/stablesr_turbo/portrait-sr-a100}"

# Apply the portrait seed schedule only inside this disposable A100 container.
exec bash "$root/scripts/run_a100.sh" a100-cu124-stablesr-turbo bash -ec '
    patch -p1 --fuzz=0 -d /opt/tianyi/stablesr-turbo < dockerfiles/stablesr-turbo-muxic500.patch
    export PYTHONPATH="/opt/tianyi/skimage025:$PYTHONPATH"
    exec python -m evaluation.portrait_sr._stablesr_MUXIC500 --output-dir /outputs
'
