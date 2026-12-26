#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sail-recon -m tianyi.platforms.MLU_590.sail_recon.infer "$@"
