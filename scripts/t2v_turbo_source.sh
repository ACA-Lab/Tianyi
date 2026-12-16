#!/usr/bin/env bash
set -eu

variant=$1
shift
source_dir=$(mktemp -d)
revision=eaae323f10d136796a33e8f5304ed50e40def570
if [[ -n "${T2V_TURBO_SOURCE:-}" && "$variant" == ms ]]; then
    cp -r "$T2V_TURBO_SOURCE"/{model_scope,pipeline,scheduler,utils} "$source_dir/"
else
    curl -fsSL "https://codeload.github.com/Ji4chenLi/t2v-turbo/tar.gz/$revision" -o "$source_dir/source.tgz"
    tar -xzf "$source_dir/source.tgz" --strip-components=1 -C "$source_dir" --wildcards \
        '*/configs/inference_t2v_512_v2.0.yaml' '*/lvdm' '*/pipeline' '*/scheduler' '*/utils' '*/model_scope'
fi
if [[ "$variant" == ms ]]; then
    patch --fuzz=0 -d "$source_dir" -p1 < /workspace/tianyi/models/t2v_turbo_ms/diffusers.patch
fi
export T2V_TURBO_SOURCE="$source_dir"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
