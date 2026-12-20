#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/imgedit-judge:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/tokenizers-0.21.2:/opt/tianyi/transformers-4.51:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.klein_9b_synvis_face_swap.infer "$@"
