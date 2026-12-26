#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ic-custom -m tianyi.platforms.MLU_590.ic_custom.infer "$@"
