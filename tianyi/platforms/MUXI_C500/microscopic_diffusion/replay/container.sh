#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
image=sha256:24632c70ebbbb24bb67fba69f2b03d2cdc33e2f23f98a56139eb2308c96b259f
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$image"
test -f "$HF_HOME/hub/models--Fictiverse--Stable_Diffusion_Microscopic_model/snapshots/ce0b13ae475f042b467d0b1e9ddfb2d68f09cafb/model_index.json"
test -f "$TRITON_ROOT/triton/_C/libtriton.so"
test "$(sha256sum "$PHOTO_OPS/operators.so"|cut -d' ' -f1)" = 6a5faec5ec8627fc5d68a140a59f5a86574a5ddeacfbb45eaba1d5a6b94eedde
test "$(sha256sum "$MATH_TABLE"|cut -d' ' -f1)" = 5342d5fae7c8c3ee045232e07303168f2f84d369575b20fead7d82fd4c371dac
opts=(--network none --cpus 4 --shm-size 2g --entrypoint /usr/bin/env --workdir /workspace
 -v /opt/maca-3.5.3:/opt/maca:ro -v /opt/mxdriver:/opt/mxdriver:ro -v /opt/muxi-runtime/cu-bridge-3.5.3.18:/opt/muxi-runtime/cu-bridge-3.5.3.18:ro
 -e MACA_PATH=/opt/maca -e LD_LIBRARY_PATH=/opt/muxi-runtime/cu-bridge-3.5.3.18:/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib
 -v "$PWD:/workspace:ro" -v "$HF_HOME:/hf:ro" -v "$TRITON_ROOT:/vendor:ro"
 -v "$PHOTO_OPS:/opt/tianyi/photomaker:ro" -v "$MATH_TABLE:/assets/photomaker.npz:ro"
 -e HF_HOME=/hf -e TORCH_HOME=/hf/torch -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1
 -e BACKEND=c500 -e MCDNN_USE_DETERMINISTIC_ALGO=1)
inferpath=/workspace:/vendor:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/imgedit-judge
cpu=(docker run --pull never --rm --log-driver none --read-only --tmpfs /tmp:rw,exec,size=4g --memory 24g)
py=("$image" -u PYTORCH_ENABLE_SAME_RAND_A100 /usr/bin/python3 -Bu)
