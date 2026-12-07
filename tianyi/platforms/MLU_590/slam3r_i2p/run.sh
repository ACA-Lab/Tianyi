#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --slam3r -m tianyi.platforms.MLU_590.slam3r_i2p.infer "$@"
