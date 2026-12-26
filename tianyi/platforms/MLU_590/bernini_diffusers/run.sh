#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --bernini-diffusers -m tianyi.platforms.MLU_590.bernini_diffusers.infer "$@"
