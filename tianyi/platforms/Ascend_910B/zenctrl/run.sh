#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/zenctrl:/opt/flux:/opt/sd1:/opt/wan
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.zenctrl_gso30.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.zenctrl.infer "$@"
