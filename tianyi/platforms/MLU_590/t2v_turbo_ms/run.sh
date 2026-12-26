#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --t2v-turbo-ms -m tianyi.platforms.MLU_590.t2v_turbo_ms.infer "$@"
