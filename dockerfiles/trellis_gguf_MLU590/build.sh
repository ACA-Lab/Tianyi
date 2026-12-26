#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
src=/source
dst=/opt/tianyi/trellis-cpp
build=/build/tree
site=/torch/venv3/pytorch/lib/python3.12/site-packages
mlu=$site/torch_mlu/csrc
ggml=$src/thirdparty/ggml
mkdir -p "$ggml" "$dst"
tar -xzf /tmp/trellis.cpp.tgz -C "$src" --strip-components=1
tar -xzf /tmp/ggml.tgz -C "$ggml" --strip-components=1
patch -p1 --fuzz=0 -d "$src" < trellis.patch

includes=(-I"$site/torch/include" -I"$site/torch/include/torch/csrc/api/include"
          -I"$mlu/include" -I/usr/local/neuware/include)
libs=(-L"$site/torch/lib" -L"$mlu/lib" -L/usr/local/neuware/lib64)
c++ -std=c++17 -O2 -fPIC -shared "${includes[@]}" mlu_deform40.cpp \
    "${libs[@]}" -Wl,--no-as-needed -ltorch_mlu -ltorch_cpu -lc10 -lcnrt -o "$dst/libdeform.so"

cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DTRELLIS_WEBP=OFF \
    -DMLU_DIR="$PWD" -DDEFORM_SHA256="$(sha256sum "$dst/libdeform.so" | cut -d' ' -f1)"
cmake --build "$build" --target trellis-cli -j 2
cp -a "$build"/libggml*.so* "$src/LICENSE" "$dst/"
cp "$ggml/LICENSE" "$dst/LICENSE.ggml"
cp "$build/trellis-cli" "$dst/trellis-mlu"
install -m 755 trellis-cli "$dst/"
c++ -std=c++17 -O2 -fPIC -shared -Wl,--no-undefined -I"$ggml/include" -I"$ggml/src" \
    "${includes[@]}" -I/usr/include/python3.12 \
    ggml_backend_mlu_q4.cpp ggml_q4_mlu_bridge.cpp ggml_cnnl_f16_matmul.cpp \
    -L"$dst" "${libs[@]}" -lggml-base -ltorch_mlu -ltorch_python -ltorch_cpu -lc10 \
    -lcnnl -lcnrt -lpython3.12 -o "$dst/libggml-mlu.so"

cp "$src/thirdparty/meshoptimizer/LICENSE.md" "$dst/LICENSE.meshoptimizer"
cp "$src/thirdparty/fqms/LICENSE.md" "$dst/LICENSE.fqms"
sed -n '1,35p;3886,3927p' "$src/thirdparty/xatlas/xatlas.cpp" > "$dst/LICENSE.xatlas"
sed -n '/ALTERNATIVE A - MIT License/,/ALTERNATIVE B - Public Domain/p' \
    "$src/thirdparty/stb/stb_image.h" > "$dst/LICENSE.stb"
head -n 3 "$src/thirdparty/stb/stb_image_resize.h" >> "$dst/LICENSE.stb"
