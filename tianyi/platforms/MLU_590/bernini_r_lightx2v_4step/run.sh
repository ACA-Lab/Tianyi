#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --bernini-lightx2v -m tianyi.platforms.MLU_590.bernini_r_lightx2v_4step.infer "$@"
