#!/usr/bin/env bash
set -euo pipefail

cd /build
mkdir src
tar xzf llama-source.tgz -C src --strip-components=1
patch -p1 --fuzz=0 -d src < qwen3-vl-gguf/llama_MLU590.patch
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_TOOLS_INSTALL=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
    -DGGML_CCACHE=OFF -DGGML_BLAS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    -DLLAMA_BUILD_COMMIT=836d57176dc699a726c55418e4f96b8ca628e1bf
cmake --build build --target llama-mtmd-cli --parallel 4
mkdir dist
cp -a build/bin/llama-mtmd-cli build/bin/lib*.so* src/LICENSE dist/
export LD_LIBRARY_PATH="$PWD/dist:/torch/venv3/pytorch/lib/python3.12/site-packages/torch/lib:/usr/local/neuware/lib64:${LD_LIBRARY_PATH:-}"
ldd dist/llama-mtmd-cli > cli.ldd
if grep -F 'not found' cli.ldd; then exit 1; fi
