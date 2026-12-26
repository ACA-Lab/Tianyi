#!/usr/bin/env bash
set -euo pipefail

cd /tmp
export MACA_PATH=/opt/maca CUDA_PATH=/opt/maca/tools/cu-bridge CUDA_VERSION=11.6
export CUCC_PATH="$CUDA_PATH"
export PATH="/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxgpu_llvm/lib

mkdir llama-vision
curl -fsSL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA_VISION_REVISION" \
    | tar -xz --strip-components=1 -C llama-vision
patch --fuzz=0 -p1 -d llama-vision < llama-vision-muxic500.patch
sed '/^set(CMAKE_CUDA_ARCHITECTURES /d' "$CUDA_PATH/cmake_module/maca/CMakeDetermineCUDACompiler.cmake" > cuda-modules/CMakeDetermineCUDACompiler.cmake
cmake -S llama-vision -B vision-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_ALL_WARNINGS=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON -DGGML_CUDA_FORCE_CUBLAS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=52 -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/cucc" \
    -DCUDAToolkit_ROOT="$CUDA_PATH" -DCMAKE_MODULE_PATH="/tmp/cuda-modules;$CUDA_PATH/cmake_module/maca" \
    '-DCMAKE_CUDA_FLAGS=-std=c++17 -O3 -DNDEBUG -fPIC -Xcompiler -fPIC' '-DCMAKE_SHARED_LIBRARY_CREATE_CUDA_FLAGS=-shared -fPIC -Xcompiler -fPIC' \
    '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--no-as-needed -L/opt/maca/lib -lruntime_cu -Wl,--as-needed' \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN:/opt/maca/lib'
cmake --build vision-build --target llama-mtmd-cli -j 2

target=/opt/tianyi/llama-vision
mkdir -p "$target"
cp -a vision-build/bin/llama-mtmd-cli vision-build/bin/*.so* llama-vision/LICENSE "$target/"
