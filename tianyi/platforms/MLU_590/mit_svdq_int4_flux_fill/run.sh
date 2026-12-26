#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --svdq-flux-fill -m tianyi.platforms.MLU_590.mit_svdq_int4_flux_fill.infer "$@"
