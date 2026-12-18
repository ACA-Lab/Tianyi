#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --unianimate -m tianyi.platforms.MLU_590.unianimate_dit.infer "$@"
