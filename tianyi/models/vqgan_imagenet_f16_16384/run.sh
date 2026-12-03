#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-vqgan-jax python -m tianyi.models.vqgan_imagenet_f16_16384.infer "$@"
