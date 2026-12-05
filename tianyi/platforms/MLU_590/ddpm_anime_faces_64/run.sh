#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ddpm-anime-faces -m tianyi.platforms.MLU_590.ddpm_anime_faces_64.infer "$@"
