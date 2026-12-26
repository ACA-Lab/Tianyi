#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kairos -m tianyi.platforms.MLU_590.kairos_robot_distilled_480p.infer "$@"
