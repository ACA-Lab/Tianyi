#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/ominicontrol:/opt/tianyi/flux-dev-edit:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.53:/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/httpx-0.28
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ominicontrol_subject.infer "$@"
