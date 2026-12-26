#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/infiniteyou:/opt/tianyi/diffusers-0.36:/opt/tianyi/peft-0.17:/opt/tianyi/tokenizers-0.21.2:/opt/tianyi/infiniteyou/deps:/opt/tianyi/stable-animator/deps:/opt/tianyi/insightface:/opt/tianyi/flashtalk/deps:/opt/tianyi/httpx-0.28:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.infiniteyou.infer "$@"
