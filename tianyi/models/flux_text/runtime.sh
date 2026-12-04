#!/usr/bin/env bash
set -euo pipefail

revision=d406544eed05a4a705693ff8e50b02382879fc79
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/AMAP-ML/FluxText/tar.gz/$revision" \
    | tar -xz -C "$source_dir" --strip-components=1 --wildcards '*/src'
patch -d "$source_dir" -p1 < /workspace/tianyi/models/flux_text/vae-device.patch
PYTHONPATH="$source_dir:$PYTHONPATH" python -m tianyi.models.flux_text.infer "$@"
