#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --omniweaving -m tianyi.models.hy_omniweaving.infer "$@"
