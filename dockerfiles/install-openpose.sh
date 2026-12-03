#!/usr/bin/env sh
set -eu

root=/opt/tianyi/annotators-openpose
source=https://raw.githubusercontent.com/lllyasviel/ControlNet/ed85cd1e25a5ed592f7d8178495b4483de0331bf
mkdir -p "$root/annotator/openpose"
touch "$root/annotator/__init__.py" "$root/annotator/openpose/__init__.py"
curl -fsSL "$source/LICENSE" -o "$root/LICENSE"
for file in body.py model.py util.py LICENSE; do
    curl -fsSL "$source/annotator/openpose/$file" -o "$root/annotator/openpose/$file"
done
