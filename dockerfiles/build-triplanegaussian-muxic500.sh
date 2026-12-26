#!/usr/bin/env bash
set -euo pipefail

. /tmp/model-sources.env
build=/tmp/triplanegaussian-build
source=/opt/tianyi/triplanegaussian
mkdir -p "$build"/{pytorch3d,cuda/bin,cuda/lib64,wheels} "$source/point-e"

curl -fsSL --retry 3 "https://codeload.github.com/VAST-AI-Research/TriplaneGaussian/tar.gz/$TRIPLANEGAUSSIAN_REVISION" \
    | tar -xz -C "$source" --strip-components=1 --wildcards '*/tgs' '*/image_preprocess' '*/config.yaml' '*/infer.py' '*/LICENSE'
curl -fsSL --retry 3 "https://codeload.github.com/openai/point-e/tar.gz/$POINT_E_REVISION" \
    | tar -xz -C "$source/point-e" --strip-components=1 --wildcards '*/point_e' '*/LICENSE'
curl -fsSL --retry 3 "https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/$PYTORCH3D_REVISION" \
    | tar -xz -C "$build/pytorch3d" --strip-components=1
patch -p1 --fuzz=0 -d "$source" < /tmp/triplanegaussian-inference.patch
patch -p1 --fuzz=0 -d "$source/point-e" < /tmp/point-e-sdf.patch

export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge CUDA_HOME="$build/cuda"
ln -s "$CUCC_PATH/include" "$CUDA_HOME/include"
ln -s "$MACA_PATH/lib/libmcruntime.so" "$CUDA_HOME/lib64/libcudart.so"
printf '%s\n' '#!/usr/bin/env bash' 'exec bash "$CUCC_PATH/bin/cucc" "$@"' > "$CUDA_HOME/bin/nvcc"
chmod +x "$CUDA_HOME/bin/nvcc"
export PATH="$MACA_PATH/bin:$MACA_PATH/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$CUCC_PATH/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 FORCE_CUDA=1

python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$build/wheels" \
    "$source/tgs/models/snowflake/pointnet2_ops_lib" "$build/pytorch3d"
