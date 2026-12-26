#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-scail2 -m tianyi.platforms.MLU_590.scail2_q6_k.infer "$@"
