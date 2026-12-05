#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
card=${MLU_CARD:-0}
image=${TIANYI_MLU_IMAGE:-tianyi:mlu590-comfyui}
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
cache=${HF_HOME:-"$HOME/.cache/huggingface"}
runtime=()
case "${1:-}" in
    --score)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score --device "/dev/cambricon_ipcm$card")
        shift
        ;;
    --imgedit)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card")
        shift
        ;;
    --comfy-ltx-fp8)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card" -e TIANYI_MLU_LTX_FP8=1)
        shift
        ;;
    --comfy-ltx-gguf)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card" -e TIANYI_MLU_LTX_GGUF=1)
        shift
        ;;
    --comfy-ltx-control)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card" -e TIANYI_MLU_LTX_CONTROL=1)
        shift
        ;;
    --flux2|--flux2-kv|--wan-vace|--vbench|--ltx|--comfy-ltx)
        runtime=(--entrypoint "/usr/local/bin/tianyi-mlu-${1#--}" --device "/dev/cambricon_ipcm$card")
        shift
        ;;
esac

mkdir -p "$outputs" "$cache"
exec docker run --rm --ipc host \
    --device /dev/cambricon_ctl --device "/dev/cambricon_dev$card:/dev/cambricon_dev0" \
    -v "$root:/workspace:ro" -v "$outputs:/outputs" -v "$cache:/hf-cache" \
    -e HF_HOME=/hf-cache -e TORCH_HOME=/hf-cache/torch \
    -e HF_TOKEN -e HF_ENDPOINT -e HF_HUB_OFFLINE -e GENEVAL_CLIP_WEIGHTS \
    "${runtime[@]}" -w /workspace "$image" "$@"
