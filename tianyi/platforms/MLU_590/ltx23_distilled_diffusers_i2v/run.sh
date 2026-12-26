#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ltx -m tianyi.platforms.MLU_590.ltx23_distilled_diffusers_i2v.infer "$@"
