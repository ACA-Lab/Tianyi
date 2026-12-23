#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --midi-3d -m tianyi.platforms.MLU_590.midi_3d.infer "$@"
