#!/usr/bin/env bash
set -euo pipefail

source /build-context/model-sources.env
recipe=/build-context/pixal3d-muxic500
root=/opt/tianyi/pixal3d
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$root/naf" "$root/licenses" "$work/cubvh/third_party/eigen"
cd "$work"

fetch_source() {
    curl -fsSL --retry 3 "https://codeload.github.com/$1/tar.gz/$2" -o "${1##*/}.tar.gz"
}

fetch_source JeffreyXiang/CuMesh "$TRELLIS2_CUMESH_REVISION"
fetch_source JeffreyXiang/cubvh "$TRELLIS2_CUBVH_REVISION"
fetch_source eigen-mirror/eigen "$TRELLIS2_CUBVH_EIGEN_REVISION"
fetch_source microsoft/TRELLIS.2 "$TRELLIS2_REVISION"
fetch_source TencentARC/Pixal3D "$PIXAL3D_REVISION"
fetch_source valeoai/NAF "$PIXAL3D_NAF_REVISION"

tar -xzf CuMesh.tar.gz --strip-components=1 "CuMesh-$TRELLIS2_CUMESH_REVISION"/{cumesh,third_party/xatlas,LICENSE}
tar -xzf cubvh.tar.gz --strip-components=1 -C cubvh
tar -xzf eigen.tar.gz --strip-components=1 -C cubvh/third_party/eigen
tar -xzf TRELLIS.2.tar.gz --strip-components=2 -C "$root" "TRELLIS.2-$TRELLIS2_REVISION/o-voxel/o_voxel"
tar -xOf TRELLIS.2.tar.gz "TRELLIS.2-$TRELLIS2_REVISION/LICENSE" > "$root/licenses/TRELLIS.2"
mv cumesh "$root/"
cp LICENSE "$root/licenses/CuMesh"
cp third_party/xatlas/LICENSE "$root/licenses/xatlas"
cp cubvh/LICENSE "$root/licenses/cubvh"
cp cubvh/LICENSE_NVIDIA "$root/licenses/cubvh-NVIDIA"
cp cubvh/third_party/eigen/COPYING.* "$root/licenses/"

tar -xzf Pixal3D.tar.gz --strip-components=1 -C "$root" "Pixal3D-$PIXAL3D_REVISION"/{inference.py,pixal3d,LICENSE,NOTICE}
tar -xzf NAF.tar.gz --strip-components=1 -C "$root/naf" "NAF-$PIXAL3D_NAF_REVISION"/{hubconf.py,src,LICENSE}
patch -p1 --fuzz=0 -d "$root" < /build-context/pixal3d-inference.patch
patch -p1 --fuzz=0 --ignore-whitespace -d "$root" < "$recipe/runtime.patch"
cp "$recipe/conv_puretorch.py" "$root/pixal3d/modules/sparse/conv/"
mv "$root/inference.py" "$root/pixal3d_inference.py"

python3 "$recipe/build_bvh.py" "$work/cubvh" "$work/host"
mv host/cubvh_host_builder.so "$root/"
cd third_party/xatlas
torch=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
abi=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
inc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
g++ -shared -O2 -std=c++17 -DUSE_MACA -I/opt/maca/include -fPIC "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
    -DTORCH_EXTENSION_NAME=_cumesh_xatlas "-I$torch/include" "-I$torch/include/torch/csrc/api/include" \
    "-I$inc" xatlas.cpp binding.cpp "-L$torch/lib" -ltorch -ltorch_python -ltorch_cpu -lc10 \
    -o "$root/cumesh/_cumesh_xatlas.so"

cd "$root"
python3 "$recipe/generate_lookup.py"
g++ -shared -fPIC -O2 -fwrapv "$recipe/lut_fast.cpp" -o lut_fast.so
python3 -m pip install --no-cache-dir --no-deps --target "$root/deps" \
    opencv-python-headless==4.12.0.88 timm==1.0.22 plyfile==1.1.3
