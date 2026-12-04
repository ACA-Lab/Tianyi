#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ic-custom python -m tianyi.models.ic_custom.infer "$@"
