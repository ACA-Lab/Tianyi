#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lumina-mgpt -m tianyi.platforms.MLU_590.lumina_mgpt_2.infer "$@"
