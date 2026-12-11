#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --motiondirector -m tianyi.platforms.MLU_590.ghibli_zeroscope_motiondirector.infer "$@"
