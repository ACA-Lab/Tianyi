#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
revision=c233a919a6faee6e36a316ddd4eddababad1adf9
curl -fsSL "https://codeload.github.com/NVlabs/stylegan3/tar.gz/$revision" \
    | tar xz -C "$source_dir" --strip-components=1 --wildcards \
        '*/training/networks_stylegan2.py' '*/torch_utils/*' '*/dnnlib/*' '*/LICENSE.txt'
PYTHONPATH="$source_dir" python -m tianyi.models.stylegan2_omniart.infer "$@"
