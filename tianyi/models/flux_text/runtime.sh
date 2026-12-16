#!/usr/bin/env bash
set -euo pipefail

revision=d406544eed05a4a705693ff8e50b02382879fc79
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/AMAP-ML/FluxText/tar.gz/$revision" \
    | tar -xz -C "$source_dir" --strip-components=1 --wildcards '*/src'
patch -d "$source_dir" -p1 < /workspace/tianyi/models/flux_text/vae-device.patch
export PYTHONPATH="$source_dir:$PYTHONPATH"
if [[ ${1:-} == --mlu590 ]]; then
    shift
    sed -i 's/cuda/mlu/g' "$source_dir/src/flux/generate_fill.py"
    tianyi-mlu-python -m tianyi.platforms.MLU_590.flux_text.infer "$@"
else
    python -m tianyi.models.flux_text.infer "$@"
fi
