#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/spectral-forcing
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.spectral_forcing_700m.infer "$@"
