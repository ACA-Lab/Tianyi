#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mmlu-tr451 -m tianyi.models.llama_mesh_q4_k_m.infer "$@"
