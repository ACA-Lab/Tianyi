#!/usr/bin/env bash
set -eu

revision=904624630b2675b2137300a1eaf10f1f3dc1bfa8
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/Ammmob/PixelSmile/tar.gz/$revision" -o "$source_dir/source.tgz"
tar -xzf "$source_dir/source.tgz" -C "$source_dir" --strip-components=1 --wildcards '*/pixelsmile'
PYTHONPATH="$source_dir/pixelsmile:$PYTHONPATH" python -m tianyi.models.pixelsmile.infer "$@"
