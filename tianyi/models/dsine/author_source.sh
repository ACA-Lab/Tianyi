#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
revision=ef0c2afa32b4dd19cb8ca4567c652802cd92591c
curl -fsSL "https://codeload.github.com/baegwangbin/DSINE/tar.gz/$revision" -o "$source_dir/dsine.tar.gz"
tar -xzf "$source_dir/dsine.tar.gz" --strip-components=1 -C "$source_dir" --wildcards '*/models' '*/utils' '*/LICENSE'
export PYTHONPATH="$source_dir:$PYTHONPATH"
exec "$@"
