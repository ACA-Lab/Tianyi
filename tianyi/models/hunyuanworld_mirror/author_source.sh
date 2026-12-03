#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
revision=c61300e47ce06db2f02c8e2551aae68be7ae3a0b
curl -fsSL "https://codeload.github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/tar.gz/$revision" -o "$source_dir/mirror.tgz"
tar -xzf "$source_dir/mirror.tgz" --strip-components=1 -C "$source_dir" --wildcards \
    '*/src' '*/training' '*/submodules/gsplat/gsplat' '*/License.txt' '*/Notice.txt'
export PYTHONPATH="$source_dir:$source_dir/submodules/gsplat:$PYTHONPATH"
exec "$@"
