#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
revision=949294f290f2380a7767649f343679e24dab4410
curl -fsSL --retry 3 "https://codeload.github.com/NJU-PCALab/DiP/tar.gz/$revision"     | tar xz -C "$source_dir" --strip-components=1 --wildcards '*/src'
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m tianyi.models.dip_imagenet.infer "$@"
