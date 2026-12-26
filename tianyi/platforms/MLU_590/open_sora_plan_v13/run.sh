#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --open-sora-plan -m tianyi.platforms.MLU_590.open_sora_plan_v13.infer "$@"
