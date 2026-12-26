#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kairos-pretrained -m tianyi.platforms.MLU_590.kairos_pretrained_480p.infer "$@"
