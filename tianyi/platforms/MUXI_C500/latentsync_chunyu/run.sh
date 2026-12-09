#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/latentsync:/opt/tianyi/latentsync/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.latentsync_chunyu.infer "$@"
