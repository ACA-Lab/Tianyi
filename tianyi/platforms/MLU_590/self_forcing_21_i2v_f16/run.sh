#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --self-forcing-vace -m tianyi.platforms.MLU_590.self_forcing_21_i2v_f16.infer "$@"
