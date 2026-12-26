#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --drex-potat1 -m tianyi.platforms.MLU_590.drex_potat1.infer "$@"
