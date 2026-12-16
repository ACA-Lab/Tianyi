#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd35-ipa -m tianyi.platforms.MLU_590.instantx_sd35_large_ip_adapter.infer "$@"
