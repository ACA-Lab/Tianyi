#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/flashdreams:/opt/tianyi/flashdreams/flashdreams:/opt/tianyi/flashdreams/integrations_v2:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.omnidreams.infer "$@"
