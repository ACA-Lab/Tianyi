#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wsi-generator -m tianyi.platforms.MLU_590.wsi_generator.infer "$@"
