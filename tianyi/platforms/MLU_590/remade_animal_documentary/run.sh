#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-native-t2v -m torch.distributed.run \
  --standalone --nproc-per-node=2 --module \
  tianyi.platforms.MLU_590.remade_animal_documentary.infer "$@"
