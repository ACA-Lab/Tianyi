#!/usr/bin/env bash
set -euo pipefail

source /tmp/model-sources.env
root=/opt/tianyi/pixal3d
mkdir -p "$root/naf" "$root/licenses" /out/CuMesh /out/FlexGEMM /src/third_party/eigen
cd /out

fetch() {
    curl -fsSL --retry 3 "https://codeload.github.com/$1/tar.gz/$2" -o "${1##*/}.tar.gz"
}

fetch JeffreyXiang/CuMesh "$TRELLIS2_CUMESH_REVISION"
fetch JeffreyXiang/FlexGEMM "$TRELLIS2_FLEXGEMM_REVISION"
fetch JeffreyXiang/cubvh "$TRELLIS2_CUBVH_REVISION"
fetch eigen-mirror/eigen "$TRELLIS2_CUBVH_EIGEN_REVISION"
sha256sum -c /recipe/sources.sha256
tar xzf CuMesh.tar.gz --strip-components=1 -C CuMesh
tar xzf FlexGEMM.tar.gz --strip-components=1 -C FlexGEMM
tar xzf cubvh.tar.gz --strip-components=1 -C /src
tar xzf eigen.tar.gz --strip-components=1 -C /src/third_party/eigen

# Keep only the mesh and voxel operators required by the inference pipeline.
fetch microsoft/TRELLIS.2 "$TRELLIS2_REVISION"
tar xzf TRELLIS.2.tar.gz --strip-components=2 -C "$root" "TRELLIS.2-$TRELLIS2_REVISION/o-voxel/o_voxel"
tar xOf TRELLIS.2.tar.gz "TRELLIS.2-$TRELLIS2_REVISION/LICENSE" > "$root/licenses/TRELLIS.2"
cp -r CuMesh/cumesh FlexGEMM/flex_gemm "$root/"
cp CuMesh/LICENSE "$root/licenses/CuMesh"
cp CuMesh/third_party/xatlas/LICENSE "$root/licenses/xatlas"
cp FlexGEMM/LICENSE "$root/licenses/FlexGEMM"
cp /src/LICENSE "$root/licenses/cubvh"
cp /src/LICENSE_NVIDIA "$root/licenses/cubvh-NVIDIA"
cp /src/third_party/eigen/COPYING.* "$root/licenses/"

fetch TencentARC/Pixal3D "$PIXAL3D_REVISION"
fetch valeoai/NAF "$PIXAL3D_NAF_REVISION"
tar xzf Pixal3D.tar.gz --strip-components=1 -C "$root" "Pixal3D-$PIXAL3D_REVISION"/{inference.py,pixal3d,LICENSE,NOTICE}
tar xzf NAF.tar.gz --strip-components=1 -C "$root/naf" "NAF-$PIXAL3D_NAF_REVISION"/{hubconf.py,src,LICENSE}
patch -p1 --fuzz=0 -d "$root" < /tmp/pixal3d-inference.patch
patch -p1 --fuzz=0 --ignore-whitespace -d "$root" < /recipe/runtime.patch
mv "$root/inference.py" "$root/pixal3d_inference.py"

# Import the existing mesh helpers without changing NumPy or SciPy.
ln -s /opt/tianyi/trellis2/deps/{easydict,trimesh} "$root/"
ln -s /opt/tianyi/trellis2/trellis2/mlu_compat.py "$root/"

cd /out/CuMesh/third_party/xatlas
torch=$("$MLU_PYTHON" -c 'import os, torch; print(os.path.dirname(torch.__file__))')
abi=$("$MLU_PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
inc=$("$MLU_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')
for name in binding xatlas; do
    g++ -O2 -fPIC -std=c++17 "-D_GLIBCXX_USE_CXX11_ABI=$abi" -DTORCH_EXTENSION_NAME=_cumesh_xatlas \
        "-I$inc" "-I$torch/include" "-I$torch/include/torch/csrc/api/include" \
        -c "$name.cpp" -o "$name.o"
done
g++ -shared -fPIC binding.o xatlas.o "-L$torch/lib" "-Wl,-rpath,$torch/lib" \
    -ltorch_python -ltorch_cpu -lc10 -o "$root/cumesh/_cumesh_xatlas.so"

cd /tmp
"$MLU_PYTHON" /recipe/build_bvh.py /src /out
mv /out/cubvh_host_builder.so "$root/"
cd "$root"
"$MLU_PYTHON" /recipe/generate_lookup.py
g++ -shared -fPIC -O2 -fwrapv /recipe/lut_fast.cpp -o lut_fast.so
