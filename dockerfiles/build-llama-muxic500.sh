#!/usr/bin/env bash
set -euo pipefail

cd /tmp
source /tmp/model-sources.env
sdk_repo=https://repos.metax-tech.com/r/maca-sdk-deb
while read -r path digest; do
    curl -fsSL "$sdk_repo/$path" -o /tmp/maca.deb
    printf '%s  %s\n' "$digest" /tmp/maca.deb | sha256sum -c -
    dpkg-deb -x /tmp/maca.deb /
done < /tmp/llama-muxic500-sdk.txt
rmdir /opt/maca
ln -s /opt/maca-3.5.3 /opt/maca
printf '%s\n' 'Version:3.5.3.18' > /opt/maca/Version.txt
export MACA_PATH=/opt/maca CUDA_PATH=/opt/maca/tools/cu-bridge CUDA_VERSION=11.6
export CUCC_PATH="$CUDA_PATH"
export PATH="/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxgpu_llvm/lib

git clone --depth 1 --branch 3.5.3 https://gitee.com/metax-maca/cu-bridge.git
test "$(git -C cu-bridge rev-parse HEAD)" = 1608d1dc09325a7327f80d7f41da004ce4c4b8d6
chmod +x cu-bridge/bin/{cucc,gnu}
cmake -S cu-bridge -B bridge-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CUDA_PATH"
cmake --build bridge-build -j 2
cmake --install bridge-build

mkdir llama-src cuda-modules
mv llama-muxic500-toolkit.cmake cuda-modules/FindCUDAToolkit.cmake
curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA_B4132_REVISION" \
    | tar -xz --strip-components=1 -C llama-src
patch -p1 -d llama-src < llama-choice-log.patch
patch -p1 -d llama-src < llama-muxic500.patch
cmake -S llama-src -B llama-build -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/cucc" -DCUDAToolkit_ROOT="$CUDA_PATH" \
    -DCMAKE_MODULE_PATH="/tmp/cuda-modules;$CUDA_PATH/cmake_module/maca" \
    '-DCMAKE_CUDA_FLAGS=-fPIC -Xcompiler -fPIC' '-DCMAKE_SHARED_LIBRARY_CREATE_CUDA_FLAGS=-shared -fPIC -Xcompiler -fPIC' \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN:/opt/maca/lib'
cmake --build llama-build --target llama-perplexity -j 2

target=/opt/tianyi/llama-metax
mkdir -p "$target"
cp llama-build/bin/llama-perplexity llama-src/LICENSE "$target/"
find llama-build -type f -name '*.so' -exec cp {} "$target/" \;
