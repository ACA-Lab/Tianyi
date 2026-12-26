#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
lumina=/opt/tianyi/lumina-mgpt
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH="$lumina/lumina_mgpt:$lumina/lumina_mgpt/generate_examples:$lumina:$lumina/deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.lumina_mgpt_2.infer "$@"
