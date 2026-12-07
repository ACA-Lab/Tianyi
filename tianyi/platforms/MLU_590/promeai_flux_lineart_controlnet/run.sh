#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-pidinet -m tianyi.platforms.MLU_590.promeai_flux_lineart_controlnet.infer "$@"
