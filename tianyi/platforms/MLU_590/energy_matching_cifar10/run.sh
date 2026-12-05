#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --energy-matching -m tianyi.platforms.MLU_590.energy_matching_cifar10.infer "$@"
