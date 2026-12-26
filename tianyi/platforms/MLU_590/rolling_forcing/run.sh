#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --rolling-forcing -m tianyi.platforms.MLU_590.rolling_forcing.infer "$@"
