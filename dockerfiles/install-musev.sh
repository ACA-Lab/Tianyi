#!/usr/bin/env bash
set -euo pipefail

root=/opt/tianyi/musev
fetch_sources() {
    local directory=$1 repository=$2 revision=$3
    shift 3
    git init --quiet "$directory"
    git -C "$directory" remote add origin "https://github.com/$repository.git"
    git -C "$directory" config extensions.partialClone origin
    git -C "$directory" sparse-checkout set --no-cone "$@"
    git -C "$directory" -c http.version=HTTP/1.1 fetch --quiet --depth=1 --filter=blob:none origin "$revision"
    git -C "$directory" -c http.version=HTTP/1.1 checkout --quiet --detach FETCH_HEAD
    rm -rf "$directory/.git"
}

fetch_sources "$root" TMElyralab/MuseV 43370a6215afdfcd6d6af404350c132cd3b6eef8 \
    /LICENSE /musev/ /configs/model/ /scripts/inference/text2video.py
fetch_sources "$root/MMCM" TMElyralab/MMCM 1e2b6e6a848f0f116e8acaf0621c2ee64d3642ce /mmcm/
curl -fsSL https://raw.githubusercontent.com/TMElyralab/MMCM/56c14263af27887fb52ecc8f0b152eab7a95342c/LICENSE \
    -o "$root/MMCM/LICENSE"
fetch_sources "$root/controlnet_aux" TMElyralab/controlnet_aux 54c6c49baf68bff290679f5bb896715f25932133 \
    /LICENSE.txt /src/
fetch_sources "$root/diffusers" TMElyralab/diffusers abf2f8bf698a895cecc30a73c6ff4abb92fdce1c /LICENSE /src/
fetch_sources "$root/ip-adapter" tencent-ailab/IP-Adapter 62e4af9d0c1ac7d5f8dd386a0ccf2211346af1a2 /LICENSE /ip_adapter/
