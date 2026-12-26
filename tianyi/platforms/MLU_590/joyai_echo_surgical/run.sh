#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --joyai-echo-surgical -m tianyi.platforms.MLU_590.joyai_echo_surgical.infer "$@"
