#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --krea2-outfit -m tianyi.platforms.MLU_590.krea2_outfit_transfer.infer "$@"
