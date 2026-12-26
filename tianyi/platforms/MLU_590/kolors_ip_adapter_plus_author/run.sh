#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kolors-inpaint -m tianyi.platforms.MLU_590.kolors_ip_adapter_plus_author.infer "$@"
