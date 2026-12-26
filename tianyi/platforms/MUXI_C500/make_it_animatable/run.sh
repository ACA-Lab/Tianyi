#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/make-it-animatable:/opt/tianyi/make-it-animatable/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.make_it_animatable.infer "$@"
