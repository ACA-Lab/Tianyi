#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dcm-hunyuan -m tianyi.models.dcm_hunyuan.infer "$@"
