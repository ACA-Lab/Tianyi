#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
revision=7685b7a41949e62ed8a69309642465aee4cb89ba
curl -fsSL "https://codeload.github.com/Junyi42/LoGeR/tar.gz/$revision" -o "$source_dir/loger.tgz"
tar -xzf "$source_dir/loger.tgz" --strip-components=1 -C "$source_dir" --wildcards '*/loger' '*/README.md'
# The recorded Python 3.8 route postpones evaluation of these type annotations.
sed -i '1i from __future__ import annotations' "$source_dir/loger/models/"{layers/attention.py,layers/block.py,ttt.py}
export PYTHONPATH="$source_dir"
exec "$@"
