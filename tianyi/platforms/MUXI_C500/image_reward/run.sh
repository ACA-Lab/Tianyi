#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/imagereward:/opt/tianyi/transformers-4.51:/opt/tianyi/clean-fid:/opt/tianyi/wam:/opt/tianyi/lumina-next
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.image_reward.infer "$@"
