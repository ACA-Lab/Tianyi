#!/usr/bin/env bash
set -eu

platform=${1:-}
if [ "$platform" = "--mlu590" ]; then
    shift
fi

source_dir=$(mktemp -d)
snapshot=$(hf download jadechoghari/mar --revision a89a6d383f64d686dd08f5438a706ef48fe44540 --include '*.py' mar-base.safetensors kl16.safetensors)
package="$source_dir/mar_source"
if [ "$platform" = "--mlu590" ]; then
    mkdir "$package"
    cp "$snapshot"/*.py "$package/"
    ln -s "$snapshot"/mar-base.safetensors "$snapshot"/kl16.safetensors "$package/"
    patch --fuzz=0 -p1 -d "$package" < /workspace/tianyi/platforms/MLU_590/mar_base/device.patch
else
    ln -s "$snapshot" "$package"
fi
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
