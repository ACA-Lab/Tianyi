#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/fastgan_anime_face
fi
exec "$root/scripts/run_mlu590.sh" --fastgan -m tianyi.platforms.MLU_590.fastgan_anime_face.infer "$@"
