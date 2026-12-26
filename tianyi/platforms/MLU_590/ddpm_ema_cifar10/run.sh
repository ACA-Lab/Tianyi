#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ddpm-cifar10 -m tianyi.platforms.MLU_590.ddpm_ema_cifar10.infer "$@"
