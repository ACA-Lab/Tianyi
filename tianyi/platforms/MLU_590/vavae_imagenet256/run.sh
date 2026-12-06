#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vavae -m tianyi.platforms.MLU_590.vavae_imagenet256.infer "$@"
