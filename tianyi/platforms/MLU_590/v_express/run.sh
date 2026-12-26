#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --v-express -m tianyi.platforms.MLU_590.v_express.infer "$@"
