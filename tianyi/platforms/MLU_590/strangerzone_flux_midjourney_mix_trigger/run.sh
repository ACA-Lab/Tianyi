#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-no-tf32 -m tianyi.platforms.MLU_590.strangerzone_flux_midjourney_mix_trigger.infer "$@"
