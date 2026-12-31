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

nodes=/opt/tianyi/ltx097-controls
fetch_nodes Lightricks/ComfyUI-LTXVideo "$LTX097_CONTROL_REVISION" "$nodes/LTXVideo" \
    0d0a903918f7b26e17ed8c4e2b12ed9a962494e33d9b2468462cd86e88338c60
patch -p1 --fuzz=0 -d "$nodes/LTXVideo" < /tmp/ltx097-control-core.patch
fetch_nodes cubiq/ComfyUI_essentials "$COMFY_ESSENTIALS_REVISION" "$nodes/Essentials" \
    94b340ae79b21ab3988fdeac32a1ffb2c138a6d6e80423102c6af0d751fa8d17
fetch_nodes kijai/ComfyUI-KJNodes "$KJ_NODES_REVISION" "$nodes/KJNodes" \
    64f167aaa0c0a648b6ad22150b5eb6e353b574d93c9eda5d196cb13b1a79b7df
fetch_nodes Kosinkadink/ComfyUI-VideoHelperSuite "$VIDEO_HELPER_SUITE_REVISION" "$nodes/VideoHelperSuite" \
    29122f96ac6d43b14b1b15c758e1c4ac292fe226e6c156b71bd17fe272c4cc58
python -m pip install --no-cache-dir --no-deps --target "$nodes/deps" \
    SQLAlchemy==2.0.44 greenlet==3.2.4 alembic==1.17.2 Mako==1.3.10
ln -s /opt/tianyi/bindweave/blake3* "$nodes/deps/"

# Depth conditioning uses the newer in-context sampler.
workflow=/opt/tianyi/ltx-workflow-nodes
fetch_nodes Lightricks/ComfyUI-LTXVideo "$LTXVIDEO_REVISION" "$workflow/LTXVideo" \
    aec9f7629a9ab6c14294db88986942b443d54d35f5df3c5282dbf895b961cc43
ln -s "$nodes/KJNodes" "$nodes/VideoHelperSuite" "$workflow/"
mkdir "$workflow/bin"
ln -s "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$workflow/bin/ffmpeg"
