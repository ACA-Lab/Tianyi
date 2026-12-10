#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2-dev-peft020 -m tianyi.platforms.MLU_590.fal_flux2_dev_turbo.infer "$@"
