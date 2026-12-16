#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-dev-edit-v0 -m tianyi.platforms.MLU_590.flux_dev_edit_v0.infer "$@"
