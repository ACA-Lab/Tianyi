#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH="/opt/tianyi/kairos:/opt/tianyi/transformers-4.57:/opt/tianyi/kairos/awq:/opt/tianyi/mova/deps:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/cinescale/deps"

exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kairos_pretrained_480p.infer "$@"
