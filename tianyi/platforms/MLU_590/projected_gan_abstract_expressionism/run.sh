#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --projected-gan -m tianyi.platforms.MLU_590.projected_gan_abstract_expressionism.infer "$@"
