#!/usr/bin/env bash
set -euo pipefail
cd /build
mkdir src
tar xzf llama-source.tgz -C src --strip-components=1
patch -p1 --fuzz=0 -d src < ggml_MLU590.patch
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_MLU=ON \
    -DGGML_CUDA=OFF -DGGML_CANN=OFF -DGGML_VULKAN=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --target llama-server ggml-mlu --parallel 4
mkdir -p dist
cp -a build/bin/llama-server build/bin/lib*.so* src/LICENSE dist/
site=/torch/venv3/pytorch/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$PWD/dist:/usr/local/neuware/lib64:$site/torch/lib:$site/torch_mlu/csrc/lib:${LD_LIBRARY_PATH:-}"
ldd dist/libggml-mlu.so > backend.ldd
ldd dist/llama-server > server.ldd
if grep 'not found' backend.ldd server.ldd; then exit 1; fi
readelf --dyn-syms --wide dist/libggml-mlu.so | grep -E '[[:space:]]ggml_backend_init$'
