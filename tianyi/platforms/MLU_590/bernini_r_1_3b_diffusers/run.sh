#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --bernini-diffusers-t2v -m tianyi.platforms.MLU_590.bernini_r_1_3b_diffusers.infer "$@"
