#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mcm-t2v -m tianyi.platforms.MLU_590.motion_consistency_model.infer "$@"
