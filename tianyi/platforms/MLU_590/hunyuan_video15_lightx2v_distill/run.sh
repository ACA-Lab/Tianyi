#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lightx2v -m tianyi.platforms.MLU_590.hunyuan_video15_lightx2v_distill.infer "$@"
