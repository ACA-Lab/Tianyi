#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/google_ddpm_cifar10
fi
exec "$root/scripts/run_mlu590.sh" --ddpm-cifar10 -m tianyi.platforms.MLU_590.google_ddpm_cifar10.infer "$@"
