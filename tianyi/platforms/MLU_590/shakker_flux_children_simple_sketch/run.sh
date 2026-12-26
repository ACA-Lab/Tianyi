#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-lora039 -m tianyi.platforms.MLU_590.shakker_flux_children_simple_sketch.infer "$@"
