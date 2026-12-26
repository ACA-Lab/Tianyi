#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/tuneavideo/source011:/opt/tianyi/tuneavideo/diffusers011:/opt/tianyi/lightx2v
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.tuneavideo_df_bear_guitar.infer "$@"
