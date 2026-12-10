#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --phymotion -m tianyi.platforms.MLU_590.phymotion_causal_forcing.infer "$@"
