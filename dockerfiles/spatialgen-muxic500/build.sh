#!/usr/bin/env bash
set -euo pipefail

root=/opt/tianyi/spatialgen
source_dir=/build-context/spatialgen-muxic500
revision=b941f7883139197d3177ce6d3fc33555bd98da49
pytorch3d=ddfc55127fed1a74514cd24db08a7c2e62e76b08
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
mkdir -p "$root/deps" "$build/pytorch3d"

curl -fsSL --retry 3 "https://codeload.github.com/manycore-research/SpatialGen/tar.gz/$revision" |
    tar -xz -C "$root" --strip-components=1 "SpatialGen-$revision/LICENSE" "SpatialGen-$revision/src" \
        "SpatialGen-$revision/configs/test_spatialgen_sd21.yaml" "SpatialGen-$revision/diffusers_spatialgen"
# Two package initializers in the upstream release have no final newline.
sed 's/Model--- a\//Model\n\\ No newline at end of file\n--- a\//' /build-context/spatialgen-inference.patch |
    patch --fuzz=0 -p1 -d "$root"
patch --fuzz=0 -p1 -d "$root" < "$source_dir/inference.patch"

curl -fsSL --retry 3 "https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/$pytorch3d" |
    tar -xz -C "$build/pytorch3d" --strip-components=1
PYTORCH3D_FORCE_NO_CUDA=1 MAX_JOBS=4 python3 -m pip install --no-cache-dir --no-deps \
    --no-build-isolation --target "$root/deps" "$build/pytorch3d"
cp "$build/pytorch3d/LICENSE" "$root/LICENSE.pytorch3d"
g++ -std=c++17 -O3 -fopenmp -mavx512f -mavx512dq -mfma -ffp-contract=off -fPIC -shared \
    -I/build-context -I"$build/pytorch3d/pytorch3d/csrc/rasterize_points" \
    "$source_dir/kernels.cpp" -o "$root/kernels.so"

python3 -m pip install --no-cache-dir --target "$root/deps" \
    numpy==1.26.4 scipy==1.15.3 trimesh==4.5.3 shapely==2.1.2 omegaconf==2.3.0 \
    matplotlib==3.10.9 plotly==6.3.0 iopath==0.1.10 jaxtyping==0.2.23 typeguard==2.13.3 icecream==2.2.0
cp -as /opt/tianyi/triposf/deps/open3d "$root/deps/"
sed -i '/^import open3d.ml$/d' "$root/deps/open3d/__init__.py"
