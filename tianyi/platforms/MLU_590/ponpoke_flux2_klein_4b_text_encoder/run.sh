#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ponpoke-klein -m tianyi.platforms.MLU_590.ponpoke_flux2_klein_4b_text_encoder.infer "$@"
