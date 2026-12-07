#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/sd-image-conditioned:/opt/tianyi/sd-image-conditioned/deps:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sd_image_conditioned.infer "$@"
