#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
platform=${1:-}

fetch() {
    local destination=$1 repo=$2 revision=$3
    shift 3
    mkdir -p "$source_dir/$destination"
    curl -fsSL "https://codeload.github.com/$repo/tar.gz/$revision" \
        | tar -xz -C "$source_dir/$destination" --strip-components=1 "$@"
}

fetch comfyui Comfy-Org/ComfyUI e18f53cca9062cc6b165e16712772437b80333f2
fetch pulid_flux lldacing/ComfyUI_PuLID_Flux_ll ba90657fe6ffa8072ac169a949bfa5e4153bf48a
fetch layerstyle chflame163/ComfyUI_LayerStyle a46b1e6d26d45be9784c49f7065ba44700ef2b63 --wildcards '*/py' '*/LICENSE'

export PYTHONPATH="$source_dir/comfyui:$source_dir:${PYTHONPATH:-}"
if [ "$platform" = "--mlu590" ]; then
    shift
    patches=/workspace/tianyi/platforms/MLU_590/kontext_tryon
    patch --fuzz=0 -p1 -d "$source_dir/comfyui" < "$patches/comfyui.patch"
    patch --fuzz=0 -p1 -d "$source_dir/pulid_flux" < "$patches/pulid.patch"
    /usr/local/bin/tianyi-mlu-python -m tianyi.platforms.MLU_590.kontext_tryon.infer "$@"
else
    python -m tianyi.models.kontext_tryon.infer "$@"
fi
