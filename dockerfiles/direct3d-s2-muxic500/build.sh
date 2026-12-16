#!/usr/bin/env bash
set -euo pipefail

root=$1
sparse="$root/torchsparse"
source=$2/torchsparse
cd "$(dirname "$0")"

# Reuse TorchSparse's tensor and convolution classes without its CUDA backend.
mkdir -p "$sparse/nn" "$sparse/utils"
cp "$source/tensor.py" "$sparse/"
cp "$source/utils/"{__init__,tensor_cache,utils}.py "$sparse/utils/"
cp "$source/nn/modules/conv.py" "$sparse/nn/"
cp to_dense.py "$sparse/utils/"
cp convolution.py "$sparse/nn/functional.py"
printf 'from .tensor import SparseTensor\nfrom . import nn\n' > "$sparse/__init__.py"
echo 'from .conv import Conv3d' > "$sparse/nn/__init__.py"

ops="$root/direct3d_s2/modules/sparse/attention/spatial_sparse_attention/ops"
cp attention.py "$ops/"
sed -i -e 's/from \.compressed_attention/from .attention/' \
    -e 's/from \.selection_attention/from .attention/' "$ops/__init__.py"
# The optional UDF extension is only used for remeshing.
sed -i '/^import udf_ext$/d; /^def compute_valid_udf(/a\    import udf_ext' "$root/direct3d_s2/utils/mesh.py"
cp sitecustomize.py "$root/"
