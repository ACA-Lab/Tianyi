#!/usr/bin/env bash
set -euo pipefail

root=/opt/tianyi/geoquery/python
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
mkdir -p "$root" "$build"/{bin,gsplat,ssim,fused-ssim}
revision=1272e21a282342e89537159e4bad508b19b34157
curl -fsSL --retry 3 "https://codeload.github.com/rahul-goel/fused-ssim/tar.gz/$revision" \
    | tar -xz --strip-components=1 -C "$build/fused-ssim"
python3 -m pip install --no-cache-dir --no-deps --target "$root" gsplat==1.5.3
cp -a "$build/fused-ssim/fused_ssim" "$root/"

export MACA_PATH=/opt/maca CUCC_PATH=/opt/maca/tools/cu-bridge CUDA_HOME=/opt/maca/tools/cu-bridge
export PATH="$MACA_PATH/bin:$MACA_PATH/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$CUCC_PATH/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"
export CUDA_VERSION=11.6 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2
printf '%s\n' '#!/bin/bash' 'exec bash "$CUCC_PATH/bin/cucc" "$@"' > "$build/bin/nvcc"
printf '%s\n' '#!/bin/bash' 'exec bash "$CUCC_PATH/bin/gnu" "$@"' > "$build/bin/cxx"
chmod +x "$build/bin/"*
export PYTORCH_NVCC="$build/bin/nvcc" CXX="$build/bin/cxx"

python3 - "$root" "$build" <<'PY'
import shutil
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

root, build = map(Path, sys.argv[1:])
arch = ["-DUSE_MACA", "-DNV_ARCH_A100"]
cuda = root / "gsplat/cuda"
kernels = cuda / "csrc"
gsplat = load(
    "gsplat_cuda",
    [str(path) for path in [*sorted(kernels.glob("*.cu")), *sorted(kernels.glob("*.cpp")), cuda / "ext.cpp"]],
    extra_include_paths=[str(cuda / "include"), str(kernels / "third_party/glm")],
    extra_cflags=[*arch, "-O3", "-Wno-attributes"],
    extra_cuda_cflags=[*arch, "-O3", "-use_fast_math"],
    build_directory=str(build / "gsplat"),
    with_cuda=True,
)
source = build / "fused-ssim"
ssim = load(
    "fused_ssim_cuda",
    [str(source / "ssim.cu"), str(source / "ext.cpp")],
    extra_cflags=[*arch, "-O3"],
    extra_cuda_cflags=arch,
    build_directory=str(build / "ssim"),
    with_cuda=True,
)
shutil.copy2(gsplat.__file__, root)
shutil.copy2(ssim.__file__, root)
PY
printf '%s\n' 'from gsplat_cuda import *' > "$root/gsplat/csrc.py"
