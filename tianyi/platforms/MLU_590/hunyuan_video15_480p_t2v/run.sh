#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-video15 -m tianyi.models.hunyuan_video15_480p_t2v.infer "$@"
