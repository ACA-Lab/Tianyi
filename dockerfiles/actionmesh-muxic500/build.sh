#!/usr/bin/env bash
set -euo pipefail

root=$1
diso=$2
cd "$(dirname "$0")"

# Only the case tables and forward kernels from DISO 0.1.4 are needed.
{
    sed -e '/cuda_runtime/d' -e '/void ensure_temp_storage/,$d' "$diso/src/cudualmc.h"
    echo '};'
    sed -n '79,513p;605,709p;753,863p;907,955p;1019,1056p' "$diso/src/cudualmc.cu" \
        | sed 's/blockIdx.x \* blockDim.x + threadIdx.x/tid/g'
    echo '}'
} > forward.inc
g++ -std=c++17 -O3 -fPIC -shared dmc.cpp -o "$root/dmc.so"
cp "$diso/LICENSE" "$root/LICENSE.diso"
cp diso.py "$root/diso.py"
sed -n '102,147p' "$diso/diso/__init__.py" \
    | sed 's/self.func.apply/self.compute/;s/F\./torch.nn.functional./g' >> "$root/diso.py"

cp farthest_points.py "$root/pytorch3d/_C.py"
cp knn.py "$root/pytorch3d/ops/"
echo 'from .sample_farthest_points import sample_farthest_points' > "$root/pytorch3d/ops/__init__.py"
echo 'from .chamfer import chamfer_distance' > "$root/pytorch3d/loss/__init__.py"
patch --fuzz=0 -p1 -d "$root/actionbench" < actionbench.patch
