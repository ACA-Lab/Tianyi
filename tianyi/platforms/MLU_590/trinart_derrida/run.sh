#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diffusers036-tr457 -m tianyi.platforms.MLU_590.trinart_derrida.infer "$@"
