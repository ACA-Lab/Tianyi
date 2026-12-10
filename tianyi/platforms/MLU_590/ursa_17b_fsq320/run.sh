#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ursa -m tianyi.platforms.MLU_590.ursa_17b_fsq320.infer "$@"
