#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers035-transformers457 -m tianyi.platforms.MLU_590.sd35_large_turbox.infer "$@"
