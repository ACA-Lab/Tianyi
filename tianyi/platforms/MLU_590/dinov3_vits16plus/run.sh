#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dino-features -m tianyi.platforms.MLU_590.dinov3_vits16plus.infer "$@"
