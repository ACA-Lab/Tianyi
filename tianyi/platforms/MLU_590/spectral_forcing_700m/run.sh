#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --spectral-forcing -m tianyi.platforms.MLU_590.spectral_forcing_700m.infer "$@"
