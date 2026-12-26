#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.fewshot_anime_face_ddpm.infer "$@"
