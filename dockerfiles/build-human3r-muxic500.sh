#!/usr/bin/env bash
set -euo pipefail

source /tmp/model-sources.env
root=/opt/tianyi/human3r
mkdir -p "$root/deps"
curl -fsSL --retry 3 "https://codeload.github.com/fanegg/Human3R/tar.gz/$HUMAN3R_REVISION" \
    | tar -xz -C "$root" --strip-components=1 --wildcards '*/src' '*/demo.py' '*/add_ckpt_path.py' '*/LICENSE'
patch --fuzz=0 -p1 -d "$root" < /tmp/human3r-inference.patch

# The published checkpoint also stores the constructor arguments.
sed -i 's/torch.load(model_path, map_location="cpu")/torch.load(model_path, map_location="cpu", weights_only=False)/' \
    "$root/src/dust3r/model.py"

export MACA_PATH=/opt/maca CUDA_HOME=/opt/maca/tools/cu-bridge
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"
torch=$(python3 -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
abi=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
python_include=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
headers=(-I"$torch/include" -I"$torch/include/torch/csrc/api/include")
for path in "$MACA_PATH"/include{,/mcr,/mcblas,/mcfft,/mcsolver,/mcdnn,/common,/mcsparse,/mcrand,/mckl,/mcsml,/mctx,/thrust/detail} \
    "$CUDA_HOME/include" "$torch/include/ATen/native/cuda" "$python_include"; do
    headers+=("-I$path")
done

curope="$root/src/croco/models/curope"
mxcc="$MACA_PATH/mxgpu_llvm/bin/mxcc"
"$mxcc" -std=c++17 -DUSE_MACA -D__CUDACC__ -fPIC "${headers[@]}" \
    -c "$curope/kernels.cu" -o /tmp/curope-kernels.o
g++ -std=c++17 -DUSE_MACA -D_GLIBCXX_USE_CXX11_ABI="$abi" -DTORCH_EXTENSION_NAME=curope \
    -fPIC "${headers[@]}" -c "$curope/curope.cpp" -o /tmp/curope-host.o
"$mxcc" -shared -o "$root/deps/curope.so" /tmp/curope-host.o /tmp/curope-kernels.o \
    -L"$torch/lib" -L"$MACA_PATH/lib" -ltorch_python -ltorch -ltorch_cpu -lc10 -lmcruntime
