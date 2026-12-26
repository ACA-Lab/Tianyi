#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --make-it-animatable -m tianyi.platforms.MLU_590.make_it_animatable.infer "$@"
