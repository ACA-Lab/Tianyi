#!/bin/bash
set -eu
export MACA_PATH=/opt/maca CUDA_HOME=/opt/maca/tools/cu-bridge CUCC_PATH=/opt/maca/tools/cu-bridge
export PATH="$MACA_PATH/bin:$MACA_PATH/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="$CUCC_PATH/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib"
export CUDA_VERSION=11.6 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2
printf '%s\n' '#!/bin/bash' 'exec bash "$CUCC_PATH/bin/cucc" "$@"' > nvcc
printf '%s\n' '#!/bin/bash' 'exec bash "$CUCC_PATH/bin/gnu" "$@"' > cxx
chmod +x nvcc cxx
export PYTORCH_NVCC="$PWD/nvcc"
python3 -B build.py /opt/tianyi/mofa-hybrid
