#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --abot-world -m tianyi.platforms.MLU_590.abot_world_0_5b_lf.infer "$@"
