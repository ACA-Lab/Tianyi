#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --stablesr-turbo -m tianyi.models.stablesr_turbo.infer "$@"
