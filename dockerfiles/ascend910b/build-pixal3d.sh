#!/usr/bin/env bash
set -euo pipefail

source ./model-sources.env
recipe=$PWD
PIXAL3D_REVISION=f7cf38429b0bd264f1995f0f8743a88b1c728b94
PIXAL3D_NAF_REVISION=37f2dfc180f2de53d98bd601109c0da0dd6b0f43
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
root=/opt/tianyi/pixal3d
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$root/naf" "$root/licenses" "$work/cubvh/third_party/eigen"
cd "$work"

fetch_source() {
    python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/$1/tar.gz/$2', '${1##*/}.tar.gz')"
    echo "$3  ${1##*/}.tar.gz" | sha256sum -c -
}

fetch_source JeffreyXiang/CuMesh "$TRELLIS2_CUMESH_REVISION" 2a61b3fca7cbc584af2daa7e8ac74a863525dfe3a538879bf73a60c153b057d5
fetch_source JeffreyXiang/cubvh "$TRELLIS2_CUBVH_REVISION" e5414efdc0a25882478b6e5db253e8ec50d81f06133e1e1eab5295dca8405be1
fetch_source eigen-mirror/eigen "$TRELLIS2_CUBVH_EIGEN_REVISION" 4474797c3b711dc23d010c25f6fb448715920ddf2fb6b3d8fff89f2cf4ab4911
fetch_source microsoft/TRELLIS.2 "$TRELLIS2_REVISION" 65729b2e0d6a96b429379e4cf04c67be38880fcca57e4673e94f300854e75389
fetch_source TencentARC/Pixal3D "$PIXAL3D_REVISION" 0eeeb947f0657d56a6b96fe873049b226a6e46e6e2060d904c57ae4ea6f2a2ec
fetch_source valeoai/NAF "$PIXAL3D_NAF_REVISION" 2afa7c146823a4518b7885418f1aabf537b0d8492d07dd60a98bf34333b21e47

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
patch -p1 --fuzz=0 -d "$root" < "$recipe/pixal3d-inference.patch"
mv "$root/inference.py" "$root/pixal3d_inference.py"

python3 "$recipe/build_bvh.py" "$work/cubvh" "$work/host"
mv host/cubvh_host_builder.so "$root/"
cd third_party/xatlas
torch=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
abi=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
inc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
g++ -shared -O2 -std=c++17 -fPIC "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
    -DTORCH_EXTENSION_NAME=_cumesh_xatlas "-I$torch/include" "-I$torch/include/torch/csrc/api/include" \
    "-I$inc" xatlas.cpp binding.cpp "-L$torch/lib" -ltorch -ltorch_python -ltorch_cpu -lc10 \
    -o "$root/cumesh/_cumesh_xatlas.so"

g++ -std=c++17 -O3 -fPIC -shared "$recipe/pixal3d-uv.cpp" -o "$root/uv_kernel.so"
ln -s /opt/audio/pooch /opt/audio/platformdirs /opt/tianyi/triposg/cv2 "$root/"
