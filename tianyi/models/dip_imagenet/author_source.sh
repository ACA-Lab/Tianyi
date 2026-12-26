#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
. /workspace/dockerfiles/model-sources.env
curl -fsSL --retry 3 "https://codeload.github.com/NJU-PCALab/DiP/tar.gz/$DIP_REVISION"     | tar xz -C "$source_dir" --strip-components=1 --wildcards '*/src'
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m tianyi.models.dip_imagenet.infer "$@"
