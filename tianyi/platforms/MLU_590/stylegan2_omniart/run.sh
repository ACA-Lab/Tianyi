#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --stylegan2-omniart -m tianyi.platforms.MLU_590.stylegan2_omniart.infer "$@"
