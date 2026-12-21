#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --align3r -m tianyi.platforms.MLU_590.align3r_depthpro.infer "$@"
