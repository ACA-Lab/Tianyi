#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-union -m tianyi.platforms.MLU_590.controlnet_union_promax.infer "$@"
