#!/usr/bin/env bash
set -euo pipefail

python=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/flash-attn"
if [[ $# -eq 2 ]]; then
    export CUDA_HOME=$2
else
    export CUDA_HOME="$work/cuda"
    mkdir -p "$CUDA_HOME"
    for component in cuda_nvcc:12.8.93 cuda_cudart:12.8.90 cuda_cccl:12.8.90; do
        name=${component%:*}
        version=${component#*:}
        url="https://developer.download.nvidia.com/compute/cuda/redist/$name/linux-x86_64/$name-linux-x86_64-$version-archive.tar.xz"
        curl -fsSL "$url" -o "$work/tool.tar.xz"
        tar -xJf "$work/tool.tar.xz" --strip-components=1 -C "$CUDA_HOME"
    done
fi
export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH"

source_url=https://files.pythonhosted.org/packages/3b/b2/8d76c41ad7974ee264754709c22963447f7f8134613fd9ce80984ed0dab7/flash_attn-2.8.3.tar.gz
curl -fsSL "$source_url" -o "$work/flash-attn.tgz"
tar -xzf "$work/flash-attn.tgz" --strip-components=1 -C "$work/flash-attn"
cd "$work/flash-attn"
export TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTN_CUDA_ARCHS=80 FLASH_ATTENTION_FORCE_BUILD=TRUE
MAX_JOBS=2 NVCC_THREADS=2 "$python" setup.py bdist_wheel --dist-dir "$work/wheels"
"$python" -m pip install --no-cache-dir --no-deps "$work"/wheels/*.whl
