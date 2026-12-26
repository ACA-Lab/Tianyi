#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideo-sat -m tianyi.models.cogvideox15_5b_sat.infer "$@"
