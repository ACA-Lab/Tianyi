#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --allegro-t2v -m tianyi.platforms.MLU_590.allegro_t2v_40x720p.infer "$@"
