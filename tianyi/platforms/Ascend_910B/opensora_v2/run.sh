#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/opensora-v2:/opt/tianyi/opensora-v2/deps:/opt/tianyi/hi3d/deps:/opt/sd1:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.opensora_v2.infer "$@"
