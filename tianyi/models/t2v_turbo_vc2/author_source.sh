#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
revision=eaae323f10d136796a33e8f5304ed50e40def570
curl -fsSL "https://codeload.github.com/Ji4chenLi/t2v-turbo/tar.gz/$revision" -o "$source_dir/source.tgz"
tar -xzf "$source_dir/source.tgz" --strip-components=1 -C "$source_dir" --wildcards \
    '*/configs/inference_t2v_512_v2.0.yaml' '*/lvdm' '*/pipeline' '*/scheduler' '*/utils'
export T2V_TURBO_SOURCE="$source_dir"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
