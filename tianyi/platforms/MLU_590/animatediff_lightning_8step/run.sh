#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --animatediff-lightning -m tianyi.platforms.MLU_590.animatediff_lightning_8step.infer "$@"
