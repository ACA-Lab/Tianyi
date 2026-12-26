#!/usr/bin/env bash
set -euo pipefail

build_dir=${1:-/tmp/triposf-build}
mkdir -p "$build_dir"/{torchsparse,torch-scatter,cuda/bin,cuda/lib64,wheels}
curl -fsSL --retry 3 https://codeload.github.com/mit-han-lab/torchsparse/tar.gz/385f5ce8718fcae93540511b7f5832f4e71fd835 \
    | tar -xz -C "$build_dir/torchsparse" --strip-components=1
curl -fsSL --retry 3 https://codeload.github.com/rusty1s/pytorch_scatter/tar.gz/140d3ad677aae615767412873b90982cbf97d35d \
    | tar -xz -C "$build_dir/torch-scatter" --strip-components=1
patch --fuzz=0 -p1 -d "$build_dir/torchsparse" < /tmp/torchsparse-muxic500.patch

export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_HOME="$build_dir/cuda" CUDA_INCLUDE="$CUCC_PATH/include"
export SPHASH_INCLUDE=${SPHASH_INCLUDE:-/usr/include}
ln -sf "$CUDA_INCLUDE" "$CUDA_HOME/include"
ln -sf "$MACA_PATH/lib/libmcruntime.so" "$CUDA_HOME/lib64/libcudart.so"
printf '%s\n' '#!/usr/bin/env bash' 'exec bash "$CUCC_PATH/bin/cucc" "$@"' > "$CUDA_HOME/bin/nvcc"
chmod +x "$CUDA_HOME/bin/nvcc"
export PATH="$MACA_PATH/bin:$MACA_PATH/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$CUCC_PATH/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 FORCE_CUDA=1
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$build_dir/wheels" "$build_dir/torchsparse"
export FORCE_CUDA=0 FORCE_ONLY_CUDA=1
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$build_dir/wheels" "$build_dir/torch-scatter"
cp "$build_dir/torchsparse/LICENSE" "$build_dir/wheels/torch-sparse.LICENSE"
cp "$build_dir/torch-scatter/LICENSE" "$build_dir/wheels/torch-scatter.LICENSE"
