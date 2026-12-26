#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-tf32 -m tianyi.platforms.MLU_590.photo_restore_kontext.infer "$@"
