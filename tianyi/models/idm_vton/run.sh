#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-idm-vton \
    bash /workspace/tianyi/models/idm_vton/runtime.sh tianyi.models.idm_vton.infer "$@"
