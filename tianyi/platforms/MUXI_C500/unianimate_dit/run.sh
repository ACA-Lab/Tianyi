#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/unianimate:/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview:/opt/tianyi/krea2-diffsynth/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.unianimate_dit.infer "$@"
