#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lakonlab python -m tianyi.models.asymflux2_klein_9b.infer "$@"
