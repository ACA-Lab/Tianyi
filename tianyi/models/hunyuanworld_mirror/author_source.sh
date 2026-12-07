#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
revision=c61300e47ce06db2f02c8e2551aae68be7ae3a0b
curl -fsSL "https://codeload.github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/tar.gz/$revision" -o "$source_dir/mirror.tgz"
printf '%s  %s\n' c462b3d46fc6228cac8b611dddc8306a9ad89611929274dd3c95bb7b2f02caf2 "$source_dir/mirror.tgz" | sha256sum -c -
tar -xzf "$source_dir/mirror.tgz" --strip-components=1 -C "$source_dir" --wildcards \
    '*/src' '*/training' '*/submodules/gsplat/gsplat' '*/License.txt' '*/Notice.txt'
if [ "${1:-}" = --mlu590 ]; then
    patch -l --fuzz=0 -p1 -d "$source_dir" < "$(dirname "$0")/../../platforms/MLU_590/hunyuanworld_mirror/worldmirror_MLU590.patch"
    shift
fi
export PYTHONPATH="$source_dir:$source_dir/submodules/gsplat:$PYTHONPATH"
exec "$@"
