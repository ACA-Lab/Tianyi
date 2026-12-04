#!/usr/bin/env bash
set -euo pipefail

revision=44cb01103f9f5051c65e5fc0493ad9721bc9b375
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/patil-suraj/vqgan-jax/tar.gz/$revision" |
    tar -xz -C "$source_dir" --strip-components=1 \
        "vqgan-jax-$revision/vqgan_jax/configuration_vqgan.py" \
        "vqgan-jax-$revision/vqgan_jax/modeling_flax_vqgan.py"
PYTHONPATH="$source_dir:$PYTHONPATH" "$@"
