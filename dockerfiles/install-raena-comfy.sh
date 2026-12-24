#!/usr/bin/env bash
set -euo pipefail

root=$1
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT

comfy=71ed4a399ec76a75aa2870b772d2022e4b9a69a3
latent=edba1e89850ef116a723f0ae67393643bc9bf8c5
samplers=7750bf7800b6ad9d670308a09989fc0c04c40cec
nodes="$root/custom_nodes"
mkdir -p "$nodes"/{GGUF,rgthree,42lux,RES4LYF}

extract() {
    curl -fsSL --retry 3 --max-time 120 "$1" -o "$work/source.tar.gz"
    tar -xzf "$work/source.tar.gz" -C "$2" --strip-components=1
}

extract "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/$comfy" "$root"
extract "https://codeload.github.com/evgeniy123/ComfyUI-42lux/tar.gz/$latent" "$nodes/42lux"
extract "https://codeload.github.com/ClownsharkBatwing/RES4LYF/tar.gz/$samplers" "$nodes/RES4LYF"
curl -fsSL --retry 3 --max-time 120 https://cdn.comfy.org/city96/ComfyUI-GGUF/1.1.4/node.zip -o "$work/gguf.zip"
curl -fsSL --retry 3 --max-time 120 https://cdn.comfy.org/rgthree/rgthree-comfy/1.0.2508241658/node.zip -o "$work/rgthree.zip"
printf '%s  %s\n' \
    e4b43d2d3f372312ee8be771c4e5ffccdd62854b4a4eca8f20aad4a5631c5a12 "$work/gguf.zip" \
    445734f9dd45a32b78c02975025bbbb71eee25e99ab1149a10aa7a6f9f79489f "$work/rgthree.zip" | sha256sum -c -
python3 -m zipfile -e "$work/gguf.zip" "$nodes/GGUF"
python3 -m zipfile -e "$work/rgthree.zip" "$nodes/rgthree"
