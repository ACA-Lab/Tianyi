#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/ddpm_cifar10_demo
fi
exec "$root/scripts/run_mlu590.sh" --ddpm-cifar10 -m tianyi.platforms.MLU_590.ddpm_cifar10_demo.infer "$@"
