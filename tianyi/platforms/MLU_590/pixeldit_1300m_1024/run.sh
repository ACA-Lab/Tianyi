#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pixeldit-t2i -m tianyi.platforms.MLU_590.pixeldit_1300m_1024.infer "$@"
