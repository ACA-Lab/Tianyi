#!/usr/bin/env bash
set -eu

revision=2b2af644d4420728541baf7ceef125e10708c800
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/finegrain-ai/finegrain-toolbox/tar.gz/$revision" -o "$source_dir/source.tgz"
tar -xzf "$source_dir/source.tgz" -C "$source_dir" --strip-components=1 --wildcards '*/src/finegrain_toolbox'
PYTHONPATH="$source_dir/src:$PYTHONPATH" python -m tianyi.models.finegrain_product_placement.infer "$@"
