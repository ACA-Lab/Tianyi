#!/usr/bin/env bash
set -eu

. /tmp/video-sources.env

fetch_nodes() {
    local repo=$1 revision=$2 dest=$3 sha256=$4
    local archive="/tmp/$revision.tgz"
    curl -fsSL --retry 3 "https://codeload.github.com/$repo/tar.gz/$revision" -o "$archive"
    echo "$sha256  $archive" | sha256sum -c -
    mkdir -p "$dest"
    tar -xzf "$archive" --strip-components=1 -C "$dest"
    rm "$archive"
}

# The original two-stage sampler uses the 0.9.8 node API.
core=/opt/tianyi/comfy-ltx098
nodes=$core/custom_nodes
fetch_nodes Comfy-Org/ComfyUI "$COMFY098_CORE_REVISION" "$core" \
    34115eaad91e3c5449d1d0efee34f57f626653c9f6a53ee38115415f7ff5916a
fetch_nodes Lightricks/ComfyUI-LTXVideo "$COMFY098_LTX_REVISION" "$nodes/LTXVideo" \
    cea37fd28f0c3ac4ed9b515463e90bda065383311d5c1d71cac9233c77e486fb
fetch_nodes kijai/ComfyUI-KJNodes "$COMFY098_KJ_REVISION" "$nodes/KJNodes" \
    4d83a10ce891b395fca2acba3442f05b8f1f9ccbcc32c77b780d5c814d2552ab
fetch_nodes Kosinkadink/ComfyUI-VideoHelperSuite "$COMFY098_VHS_REVISION" "$nodes/VideoHelperSuite" \
    ff292582eda1d673d3c6980666ad11bc1eda111e2f5799cfaba688dc964b6304
python -m pip install --no-cache-dir --no-deps --target "$core/deps" color-matcher==0.6.0 mss==10.2.0
ln -s /opt/tianyi/nava/deps/torchaudio* /opt/tianyi/sana/tomli* "$core/deps/"
