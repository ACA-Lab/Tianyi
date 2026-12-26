#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sparsectrl-scribble -m tianyi.platforms.MLU_590.animatediff_sparsectrl_scribble.infer "$@"
