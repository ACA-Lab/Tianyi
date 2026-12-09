#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pyramid-flow -m tianyi.platforms.MLU_590.pyramid_flow_miniflux.infer "$@"
