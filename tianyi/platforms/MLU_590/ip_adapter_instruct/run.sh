#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ip-adapter-instruct -m tianyi.platforms.MLU_590.ip_adapter_instruct.infer "$@"
