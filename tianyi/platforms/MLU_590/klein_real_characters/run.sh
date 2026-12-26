#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-039-451-pillow -m tianyi.platforms.MLU_590.klein_real_characters.infer "$@"
