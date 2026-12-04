#!/usr/bin/env bash
set -euo pipefail

revision=8fcf1da48f9c5252fe0a0b8dc842e07b6efcd745
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/baaivision/Emu3.5/tar.gz/$revision" \
    | tar -xz -C "$source_dir" --strip-components=1 --wildcards \
        '*/src' '*/configs/example_config_x2i.py' '*/inference.py' '*/LICENSE'
patch --fuzz=0 -d "$source_dir" -p1 < /workspace/tianyi/models/emu35_image/a100.patch
PYTHONPATH="$source_dir:$PYTHONPATH" python -m tianyi.models.emu35_image.infer "$@"
