#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --crypto-gan -m tianyi.platforms.MLU_590.crypto_gan.infer "$@"
