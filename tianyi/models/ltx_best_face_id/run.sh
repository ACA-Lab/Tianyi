#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-best-face-id python -m tianyi.models.ltx_best_face_id.infer "$@"
