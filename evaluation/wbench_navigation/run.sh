#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../.." && pwd)
"$root/scripts/run_a100.sh" a100-cu124-gamecraft python -m evaluation.wbench_navigation.generate "$@"
exec "$root/scripts/run_a100.sh" a100-cu124-wbench-navigation python -m evaluation.wbench_navigation.evaluate "$@"
