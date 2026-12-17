#!/usr/bin/env bash
set -euo pipefail

cd /build
mkdir llama dist
tar -xzf llama.tgz --strip-components=1 -C llama
patch -d llama -p1 < llama-choice-log.patch
patch -d llama -p1 < llama-mesh_MLU590/register.patch
cp -r llama-mesh_MLU590/ggml-mlu llama/ggml/src/

cmake -S llama -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_MLU=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_BLAS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'
cmake --build build --target llama-perplexity -j 8
cp build/bin/llama-perplexity llama/LICENSE dist/
find build -name 'lib*.so' -exec cp -L {} dist/ \;
