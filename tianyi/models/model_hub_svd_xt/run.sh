#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-svd040 python -m tianyi.models.model_hub_svd_xt.infer "$@"
