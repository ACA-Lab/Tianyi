#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --opensora-v2 -m tianyi.platforms.MLU_590.opensora_v2.infer "$@"
