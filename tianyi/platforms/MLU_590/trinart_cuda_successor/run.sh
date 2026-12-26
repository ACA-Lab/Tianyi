#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --trinart -m tianyi.platforms.MLU_590.trinart_cuda_successor.infer "$@"
