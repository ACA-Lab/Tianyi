#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nvidia-harmonizer -m tianyi.platforms.MLU_590.nvidia_harmonizer.infer "$@"
