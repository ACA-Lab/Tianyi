#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
trap 'rm -r -- "$source_dir"' EXIT
revision=57fa9f3a79eae1079c279968cdb9d82c75fa7c86
source="HunyuanWorld-1.0-$revision/hy3dworld/models"
curl -fsSL "https://codeload.github.com/Tencent-Hunyuan/HunyuanWorld-1.0/tar.gz/$revision" \
    | tar -xz --strip-components=1 -C "$source_dir" "$source/pano_generator.py" "$source/pipelines.py"
PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}" "$@"
