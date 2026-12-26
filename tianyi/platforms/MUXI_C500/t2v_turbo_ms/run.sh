#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash /workspace/scripts/t2v_turbo_source.sh ms \
  python3 -B -m tianyi.platforms.MUXI_C500.t2v_turbo_ms.infer "$@"
