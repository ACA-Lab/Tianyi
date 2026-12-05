#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-bernini-r-s2v python -m tianyi.models.bernini_r_s2v.infer "$@"
