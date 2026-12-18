#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cogvideox-fun-offload -m tianyi.platforms.MLU_590.cogvideox_fun_v11_reward_loras.infer "$@"
