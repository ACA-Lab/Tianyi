#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace/tianyi/platforms/Ascend_910B/make_it_animatable:/opt/tianyi/make-it-animatable:/opt/tianyi/make-it-animatable/puppeteer:/opt/sam
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.articulation_xl2.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.make_it_animatable.infer "$@"
