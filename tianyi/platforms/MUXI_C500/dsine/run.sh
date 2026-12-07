#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dsine
exec "$root/scripts/run_muxic500.sh" --bash /workspace/tianyi/models/dsine/author_source.sh \
  /usr/bin/python3 -m tianyi.platforms.MUXI_C500.dsine.infer "$@"
