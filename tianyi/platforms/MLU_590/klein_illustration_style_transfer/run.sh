#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-illustration-style -m tianyi.platforms.MLU_590.klein_illustration_style_transfer.infer "$@"
