#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-self-gradient-forcing python -m tianyi.models.self_gradient_forcing.infer "$@"
