#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
hf=${HF_HOME:-"$HOME/.cache/huggingface"}
torch=${TORCH_HOME:-"$HOME/.cache/torch"}
mkdir -p "$outputs" "$hf" "$torch"

if [[ "${1:-}" == --bash ]]; then
    shift
    set -- bash "$@"
else
    set -- python "$@"
fi

exec docker run --rm --shm-size=2g \
    --device "/dev/davinci${NPU_ID:-0}" \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend:/usr/local/Ascend:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$root:/workspace:ro" -w /workspace \
    -v "$outputs:/outputs" \
    -v "$hf:/cache/huggingface" -v "$torch:/cache/torch" \
    -e "PYTHONPATH=${TIANYI_ASCEND_PYTHONPATH:-/opt/huggingnft}" \
    "${TIANYI_ASCEND_IMAGE:-tianyi:ascend910b}" \
    bash -ec 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec "$@"' bash "$@"
