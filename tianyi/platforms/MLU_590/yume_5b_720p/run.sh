#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --yume-5b -m tianyi.models.yume_5b_720p.infer "$@"
