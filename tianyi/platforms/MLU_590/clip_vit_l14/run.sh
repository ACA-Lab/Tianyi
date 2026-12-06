#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --clip-retrieval -m tianyi.platforms.MLU_590.clip_vit_l14.infer "$@"
