#!/usr/bin/env bash
set -eu

root=/opt/tianyi/scenedreamer
export MACA_PATH=/opt/maca
export CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_HOME=/tmp/scene-cuda
export WCUDA_HOME="$CUDA_HOME"
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0
export PATH="/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH=/opt/maca/tools/cu-bridge/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib
export LIBRARY_PATH="$CUDA_HOME/lib64:/opt/maca/lib"

# PyTorch looks for nvcc and libcudart under CUDA_HOME.
mkdir -p "$CUDA_HOME/bin" "$CUDA_HOME/lib64"
ln -s "$CUCC_PATH/include" "$CUDA_HOME/include"
ln -s /opt/maca/lib/libruntime_cu.so "$CUDA_HOME/lib64/libcudart.so"
printf '%s\n' '#!/bin/bash' 'exec bash "$CUCC_PATH/bin/cucc" "$@"' >"$CUDA_HOME/bin/nvcc"
chmod +x "$CUDA_HOME/bin/nvcc"

for extension in gridencoder imaginaire/model_utils/gancraft/voxlib \
    imaginaire/third_party/upfirdn2d imaginaire/third_party/bias_act; do
    cd "$root/$extension"
    python3 setup.py build_ext --inplace
    rm -r build
done
