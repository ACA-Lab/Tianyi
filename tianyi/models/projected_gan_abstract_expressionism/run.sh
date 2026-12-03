#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-projected-gan \
    python -m tianyi.models.projected_gan_abstract_expressionism.infer "$@"
