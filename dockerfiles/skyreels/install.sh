#!/usr/bin/env bash
set -euo pipefail

base=/opt/tianyi/skyreels
patch_dir=$(cd "$(dirname "$0")" && pwd)
archive=/tmp/skyreels-source.tar.gz
curl -fsSL "https://codeload.github.com/SkyworkAI/SkyReels-V2/tar.gz/${SKYREELS_V2_REVISION}" -o "$archive"
mkdir -p "$base"
tar -xzf "$archive" --strip-components=1 -C "$base" --wildcards \
    '*/skyreels_v2_infer' '*/generate_video.py' '*/generate_video_df.py' '*/LICENSE.txt'
rm "$archive"
cp -a "$base" "$base-flash"
patch -d "$base" -p1 < "$patch_dir/sdpa.patch"

# Each archived route selected its own native code. The two 720P offload
# variants also streamed transformer shards into a meta-device module.
for variant in df t2v i2v-offload t2v-offload; do
    cp -a "$base" "$base-$variant"
done
patch -d "$base-df" -p1 < "$patch_dir/df-usp.patch"
patch -d "$base-t2v" -p1 < "$patch_dir/t2v-vae.patch"
for variant in i2v-offload t2v-offload; do
    patch -d "$base-$variant" -p1 < "$patch_dir/load-shards.patch"
    patch -d "$base-$variant" -p1 < "$patch_dir/$variant.patch"
done
patch -d /opt/tianyi/skyreels-parallel -p1 < "$patch_dir/xfuser-cpu.patch"
