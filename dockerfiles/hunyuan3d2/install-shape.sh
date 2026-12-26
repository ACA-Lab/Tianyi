#!/usr/bin/env bash
set -euo pipefail

root=$1
base="https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2/$HUNYUAN3D_2_REVISION"
shape=hy3dgen/shapegen
files=(
    LICENSE
    NOTICE
    hy3dgen/__init__.py
    "$shape"/{__init__,pipelines,postprocessors,preprocessors,schedulers,surface_loaders,utils}.py
    "$shape"/models/{__init__,conditioner}.py
    "$shape"/models/autoencoders/{__init__,attention_blocks,attention_processors,model,surface_extractors,volume_decoders}.py
    "$shape"/models/denoisers/{__init__,hunyuan3ddit,hunyuandit,moe_layers}.py
)
for file in "${files[@]}"; do
    mkdir -p "$root/$(dirname "$file")"
    curl -fsSL --retry 3 "$base/$file" -o "$root/$file"
done
