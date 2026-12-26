#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/bernini/renderer-deps:/opt/tianyi/bernini/deps:/opt/tianyi/bernini/renderer:/opt/tianyi/bernini/veomni:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bernini_r_1_3b_diffusers.infer "$@"
