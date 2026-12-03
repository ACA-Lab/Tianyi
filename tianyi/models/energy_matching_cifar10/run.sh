#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-energy-matching \
    python -m tianyi.models.energy_matching_cifar10.infer "$@"
