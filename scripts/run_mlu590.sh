#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
card=${MLU_CARD:-0}
image=${TIANYI_MLU_IMAGE:-tianyi:mlu590-comfyui}
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
cache=${HF_HOME:-"$HOME/.cache/huggingface"}
devices=(--device /dev/cambricon_ctl --device "/dev/cambricon_dev$card:/dev/cambricon_dev0")
runtime=()
network=${TIANYI_MLU_DEFAULT_NETWORK:-}
workspace=/workspace
case "${1:-}" in
    --deci-v2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/deci-v2:/opt/tianyi/imgedit:/workspace
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        shift
        ;;
    --actionmesh)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e FAST=0
            -e PYTHONPATH=/workspace:/opt/tianyi/actionmesh:/opt/tianyi/actionmesh/deps:/opt/tianyi/triposg/deps:/opt/tianyi/meshcoder/deps)
        shift
        ;;
    --skyreels-a1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python -e MPLCONFIGDIR=/tmp/matplotlib
            -e PYTHONPATH=/workspace:/opt/tianyi/skyreels-a1:/opt/tianyi/skyreels-a1/deps:/opt/tianyi/imgedit)
        shift
        ;;
    --joyhallo)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/joyhallo:/opt/tianyi/joyhallo/deps:/workspace)
        shift
        ;;
    --spatialgen)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e MPLCONFIGDIR=/tmp/matplotlib
            -e PYTHONPATH=/opt/tianyi/spatialgen:/opt/tianyi/spatialgen/deps:/workspace)
        shift
        ;;
    --shaper)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e XFORMERS_DISABLED=1
            -e OMP_NUM_THREADS=8 -e PYTHONPATH=/workspace:/opt/tianyi/shaper/deps)
        shift
        ;;
    --mtvcraft)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_MTVCRAFT_SOURCE=/opt/tianyi/mtvcraft -e NUMBA_CACHE_DIR=/tmp/numba
            -e PYTHONPATH=/workspace:/opt/tianyi/mtvcraft/mtv:/opt/tianyi/mtvcraft/deps:/opt/tianyi/imgedit)
        shift
        ;;
    --consisid)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True -e NO_ALBUMENTATIONS_UPDATE=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/consisid:/workspace)
        shift
        ;;
    --cubepart)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCHDYNAMO_DISABLE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/cubepart:/opt/tianyi/cubepart/deps:/workspace)
        shift
        ;;
    --midi-3d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/midi-3d:/opt/tianyi/midi-3d/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --nvcomposer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/nvcomposer:/opt/tianyi/nvcomposer/deps:/workspace)
        shift
        ;;
    --stdgen|--stdgen-score|--stdgen-prepare)
        stdgen=/opt/tianyi/stdgen
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            -e OMP_NUM_THREADS=3 -e MKL_NUM_THREADS=3 -e OPENBLAS_NUM_THREADS=1)
        if [ "$1" != --stdgen ]; then
            devices=()
            runtime+=(-e LIBGL_ALWAYS_SOFTWARE=1 -e PYTHONPATH="$stdgen/score:/workspace")
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH="$stdgen:$stdgen/deps:/opt/tianyi/meshcoder/deps:/workspace")
        fi
        shift
        ;;
    --hiar)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FAST=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hiar:/opt/tianyi/hiar/deps:/workspace)
        shift
        ;;
    --longvie2|--longvie2-score)
        longvie=/opt/tianyi/longvie2
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        if [ "$1" = --longvie2-score ]; then
            devices=()
            runtime+=(-e PYTHONPATH=/opt/tianyi/imdb2/deps:/workspace)
        else
            devices+=(--device /dev/cambricon_gdr --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0")
            runtime+=(-e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH="$longvie:$longvie/utils:/opt/tianyi/imgedit:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/video-encoder:/opt/tianyi/swiftvr:/workspace")
        fi
        shift
        ;;
    --sonic|--sonic-score|--sonic-prepare)
        sonic=/opt/tianyi/sonic
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e NUMBA_CACHE_DIR=/tmp/numba
            -e IMAGEIO_FFMPEG_EXE="$sonic/bin/ffmpeg"
            -e PATH="$sonic/bin:/usr/local/ffmpeg/bin:/usr/local/bin:/usr/bin:/bin"
            -e PYTHONPATH="$sonic/deps:$sonic/download:/opt/tianyi/multitalk/deps:/workspace")
        if [ "$1" = --sonic-prepare ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
            if [ "$1" = --sonic-score ]; then
                runtime+=(-e OPENBLAS_NUM_THREADS=4)
            fi
        fi
        shift
        ;;
    --sama|--sama-score)
        sama=/opt/tianyi/sama
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python -e OMP_NUM_THREADS=4)
        if [ "$1" = --sama-score ]; then
            devices=()
            runtime+=(-e PYTHONPATH="$sama/score:/workspace"
                -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH="$sama:$sama/deps:/workspace"
                -e IMAGEIO_FFMPEG_EXE="$sama/deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
        fi
        shift
        ;;
    --bernini-lightx2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TIANYI_MLU_LTX_QUANTS=1 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --bernini-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI -e PYTHONPATH=/opt/tianyi/comfy-ltx-gguf:/opt/ComfyUI:/workspace)
        shift
        ;;
    --comfy-sulphur-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_LTX_CNNL_TF32=0
            -e TIANYI_MLU_HUNYUAN_GGUF=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/gguf017:/opt/tianyi/comfy-ltx-video:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --ati)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/ati:/opt/tianyi/ati/deps:/workspace)
        shift
        ;;
    --conflux|--conflux-cpu)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e OMP_NUM_THREADS=8 -e PYTHONPATH=/opt/tianyi/conflux:/workspace)
        if [ "$1" = --conflux-cpu ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --stable-avatar)
        root_avatar=/opt/tianyi/stable-avatar
        deps=$root_avatar:$root_avatar/deps:/opt/tianyi/diffusers-036:/opt/tianyi/video-encoder
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e PYTHONPATH=$deps:/opt/tianyi/sana-video-native/720p:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --ip-adapter-instruct)
        deps=/opt/tianyi/ipadapter-instruct
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=$deps:$deps/deps:/workspace)
        shift
        ;;
    --open-sora-plan)
        deps=/opt/tianyi/open-sora-plan-v13:/opt/tianyi/video-encoder:/opt/tianyi/flux-layout
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e RAYON_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=$deps:/opt/tianyi/sana-video-native/720p:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --i1)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/i1:/workspace)
        shift
        ;;
    --joyvasa)
        root_dir=/opt/tianyi/joyvasa
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=2 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH="$root_dir:$root_dir/src/utils/dependencies/XPose:$root_dir/deps:/workspace"
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/ffmpeg42/bin/ffmpeg
            -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --videocof)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python3
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e VIDEOX_ATTENTION_TYPE=SDPA
            -e VIDEOCOF_SOURCE=/opt/tianyi/videocof -e PYTHONPATH=/opt/tianyi/videocof:/workspace)
        shift
        ;;
    --geoquery)
        geo=/opt/tianyi/geoquery
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="$geo:$geo/src:$geo/deps:/opt/tianyi/da3:/opt/tianyi/da3/src:/workspace")
        shift
        ;;
    --sd35-canny)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/sd35-native:/workspace)
        shift
        ;;
    --rudalle)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/rudalle:/opt/tianyi/rudalle/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --wan-motion-helper)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --craftsman)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e WANDB_MODE=disabled
            -e PYTHONPATH=/opt/tianyi/craftsman:/opt/tianyi/craftsman/deps:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/opt/tianyi/mvsplat/deps:/workspace)
        shift
        ;;
    --mofa-hybrid)
        mofa=/opt/tianyi/mofa-hybrid
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e "PYTHONPATH=$mofa/deps:$mofa:$mofa/sadtalker_video2pose:/workspace")
        shift
        ;;
    --openvid)
        runtime=(--entrypoint bash --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e CNNL_ALLOW_TF32=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/openvid:/opt/tianyi/fastwan-deps:/workspace)
        shift
        set -- /workspace/tianyi/models/openvid_stdit/author_source.sh --patch \
            /workspace/tianyi/platforms/MLU_590/openvid_stdit/inference.patch /usr/local/bin/tianyi-mlu-python "$@"
        ;;
    --brickgpt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=4 -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/brickgpt/src:/opt/tianyi/brickgpt/deps:/opt/tianyi/fastwan-deps:/workspace)
        shift
        ;;
    --freesplatter)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/freesplatter:/opt/tianyi/freesplatter/deps:/workspace)
        shift
        ;;
    --instantmesh)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
            -e HOME=/hf-cache -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/instantmesh:/opt/tianyi/imgedit:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --wala)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e HOME=/hf-cache -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
            -e XFORMERS_DISABLED=1 -e WALA_DINO_SOURCE=/opt/tianyi/mapanything/dinov2
            -e PYTHONPATH=/opt/tianyi/wala/deps:/opt/tianyi/wala:/opt/tianyi/mapanything/dinov2:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --face-mesh|--face-mesh-score)
        runtime=(-e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/face-mesh:/opt/tianyi/handpose:/opt/tianyi/controlnet-shuffle:/opt/tianyi/imgedit:/workspace)
        if [[ "$1" == --face-mesh-score ]]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --lamp)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/magihuman-fp8/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --hunyuan3d1)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,size=1g -e TRITON_CACHE_DIR=/triton-cache
            -e HOME=/hf-cache -e U2NET_HOME=/hf-cache/u2net -e NUMBA_CACHE_DIR=/tmp/numba
            -e PYTHONPATH=/opt/tianyi/hunyuan3d1:/opt/tianyi/hunyuan3d1/deps:/opt/tianyi/hi3d/deps:/opt/tianyi/shaper/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --zenctrl)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FAST=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e PYTHONPATH=/opt/tianyi/zenctrl:/workspace)
        shift
        ;;
    --ominicontrol)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/ominicontrol:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --ominicontrol-eval)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            -e HOME=/hf-cache -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
            -e PYTHONPATH=/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --handpose)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            -e PYTHONPATH=/opt/tianyi/handpose:/workspace)
        shift
        ;;
    --cinescale)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/cinescale:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --ctm)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/ctm/deps:/opt/tianyi/ctm/code:/workspace)
        shift
        ;;
    --flexiact)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flexiact:/opt/tianyi/lightx2v-wan:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --tryoffanyone)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/tryoffanyone:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --hypermotion)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ATTN_BACKEND=sdpa -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/hypermotion/deps:/workspace)
        shift
        ;;
    --matrix-game-3)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --entrypoint /torch/venv3/pytorch/bin/python3
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e WAN_VAE_SEGMENT_SIZE=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/matrix-game-3/deps:/workspace)
        shift
        ;;
    --dcm-hunyuan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/dcm:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --omnidreams)
        omni=/opt/tianyi/omnidreams
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TMPDIR=/outputs
            -e PYTHONPATH="$omni/deps:$omni/flashdreams:$omni/integrations_v2:/opt/tianyi/video-encoder:/workspace")
        shift
        ;;
    --magihuman-fp8)
        magi=/opt/tianyi/magihuman-fp8
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e CPU_OFFLOAD=1 -e OMP_NUM_THREADS=8 -e PYTHONPATH="/workspace:$magi:$magi/deps")
        shift
        ;;
    --seine)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/seine:/opt/tianyi/seine/deps:/workspace)
        shift
        ;;
    --yume-5b|--yume-i2v-540p)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --entrypoint /torch/venv3/pytorch/bin/python
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="/opt/tianyi/${1#--}:/opt/tianyi/yume-5b/deps:/opt/tianyi/video-encoder:/workspace"
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2)
        shift
        ;;
    --rolling-forcing)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/rolling-forcing:/opt/tianyi/rolling-forcing/deps:/workspace)
        shift
        ;;
    --causal-forcing|--self-forcing)
        source_dir=/opt/tianyi/${1#--}
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --entrypoint /torch/venv3/pytorch/bin/python
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/causal-forcing/deps:$source_dir:/workspace)
        shift
        ;;
    --causvid)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --entrypoint /torch/venv3/pytorch/bin/python
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/causvid/deps:/opt/tianyi/causvid:/workspace)
        shift
        ;;
    --srpo-refine)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-SRPO
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-SRPO:/workspace)
        shift
        ;;
    --tuneavideo-011|--tuneavideo-018|--tuneavideo-018-tr426)
        if [[ "$1" == "--tuneavideo-011" ]]; then
            packages=/opt/tianyi/tuneavideo:/opt/tianyi/animatelcm-i2v/deps
        else
            packages=/opt/tianyi/tuneavideo-018/source:/opt/tianyi/tuneavideo-018/deps:/opt/tianyi/fastwan-deps:/opt/tianyi/hunyuanimage21/deps
            if [ "$1" = --tuneavideo-018-tr426 ]; then
                packages=/opt/tianyi/tuneavideo-018/transformers426:$packages
            fi
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e "PYTHONPATH=/opt/tianyi/video-encoder:$packages:/workspace")
        shift
        ;;
    --svi-wan22)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/svi-wan22:/opt/tianyi/svi-wan22/deps:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --lynx-full)
        cards=${MLU_CARDS:-${MLU_CARD:-0,1}}
        if [[ ! $cards =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))?$ ]] ||
            [[ ${cards%,*} = "${cards#*,}" && $cards = *,* ]]; then
            echo "MLU_CARDS must contain one or two distinct card indices" >&2
            exit 2
        fi
        IFS=, read -r -a ordinals <<< "$cards"
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        for i in "${!ordinals[@]}"; do
            ordinal=${ordinals[i]}
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$i"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$i")
        done
        visible=0
        if [ "${#ordinals[@]}" -eq 2 ]; then visible=0,1; fi
        runtime=(-e MLU_VISIBLE_DEVICES="$visible" -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e USE_TF=0 -e OPENNSFW2_HOME=/hf-cache/torch/lynx -e TOKENIZERS_PARALLELISM=false
            -e NO_ALBUMENTATIONS_UPDATE=1 -e TF_CPP_MIN_LOG_LEVEL=3
            -e PYTHONPATH=/opt/tianyi/lynx:/opt/tianyi/lynx/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/facexlib:/workspace)
        shift
        ;;
    --steadydancer|--steadydancer-pose)
        dancer=/opt/tianyi/steadydancer
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            -e PYTHONPATH="$dancer:$dancer/deps:/workspace"
            -e IMAGEIO_FFMPEG_EXE="$dancer/bin/ffmpeg"
            -e PATH="$dancer/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        if [ "$1" = --steadydancer-pose ]; then
            devices=()
            runtime+=(-e STEADYDANCER_SOURCE="$dancer" -e OMP_NUM_THREADS=1)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e FAST=0
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --bindweave)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx:/opt/tianyi/gguf017:/opt/tianyi/video-encoder:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --wan22-fun|--wan22-fun-5b-control|--wan22-fun-inp)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e VIDEOX_ATTENTION_TYPE=SDPA -e OMP_NUM_THREADS=8
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/wan22-fun-5b-control:/opt/tianyi/fastwan-deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --transpixar)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/transpixar/CogVideoX:/opt/tianyi/transpixar/deps:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --phantom-wan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/phantom-wan:/opt/tianyi/video-encoder:/opt/tianyi/motionstreamer/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --ideogram4-fp8|--ideogram4-fp8-036)
        deps=/opt/tianyi/diffusers040
        if [[ $1 == --ideogram4-fp8-036 ]]; then
            deps=/opt/tianyi/diffusers-036:$deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
            -e PYTHONPATH=/opt/tianyi/ideogram4-fp8/src:$deps:/workspace)
        shift
        ;;
    --ideogram4-nf4)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/ideogram4-nf4/src:/opt/tianyi/motionstreamer/deps:/workspace)
        shift
        ;;
    --helios)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/diffusers037:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2-klein-fp8:/opt/tianyi/pid/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --videocrafter2)
        root_dir=/opt/tianyi/videocrafter2
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="$root_dir:$root_dir/scripts/evaluation:$root_dir/deps:/opt/tianyi/pyav12:/opt/tianyi/imgedit:/workspace")
        shift
        ;;
    --wan21-t2v-diffusers|--wan21-t2v-gguf|--wan21-origami|--t2v-sketch|--animov)
        deps=/opt/tianyi/video-encoder:/opt/tianyi/imgedit
        if [ "$1" = --wan21-t2v-gguf ]; then
            deps=/opt/tianyi/comfy-ltx-gguf:$deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e "PYTHONPATH=$deps:/workspace")
        if [ "$1" = --wan21-origami ]; then
            runtime+=(-e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --hunyuanimage21)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/hunyuanimage21:/opt/tianyi/hunyuanimage21/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --rose)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/rose:/opt/tianyi/rose/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --artgan)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        shift
        ;;
    --nvidia-harmonizer|--facegen-v1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --xverse)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/xverse:/opt/tianyi/xverse/deps:/workspace)
        shift
        ;;
    --boreal-qwen|--qwen-book-flatten)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --cosmos-h-surgical)
        workspace=/tianyi
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e COSMOS_INTERNAL=1 -e WANDB_MODE=offline
            -e TOKENIZERS_PARALLELISM=false -e ALBUMENTATIONS_NO_UPDATE=1 -e NO_ALBUMENTATIONS_UPDATE=1
            -e PYTHONPATH=/opt/tianyi/cosmos-h-surgical/deps:/opt/tianyi/cosmos-h-surgical:/opt/tianyi/cosmos-h-surgical/packages/cosmos-oss:/tianyi)
        shift
        ;;
    --game-editing)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/game-editing:/opt/tianyi/comfy-ltx-control:/workspace)
        shift
        ;;
    --cosmos-h-score|--ltx-depth-score|--game-editing-inputs|--mtvcraft-audio)
        devices=()
        runtime=(-e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin)
        shift
        ;;
    --animate-lcm)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/animate-lcm:/workspace)
        shift
        ;;
    --animatelcm-i2v)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/animatelcm-i2v/deps:/opt/tianyi/animatelcm-i2v:/workspace)
        shift
        ;;
    --character-gen)
        character=/opt/tianyi/character-gen
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH="$character/3D_Stage:$character/deps:/opt/tianyi/mofa-hybrid/deps:/workspace")
        shift
        ;;
    --followyourpose-score)
        devices=()
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e PYTHONPATH=/opt/tianyi/cosmos-h-resize:/opt/tianyi/followyourpose:/workspace)
        shift
        ;;
    --followyourpose)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/followyourpose:/opt/tianyi/magictime/deps:/workspace)
        shift
        ;;
    --magictime)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/magictime:/opt/tianyi/magictime/deps:/workspace)
        shift
        ;;
    --crypto-gan)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --bitdance)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/bitdance:/opt/tianyi/hunyuan-video15/deps:/workspace)
        shift
        ;;
    --genforce)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/genforce:/workspace)
        shift
        ;;
    --pony-v7)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/ComfyUI-0.18.5:/opt/tianyi/imgedit:/opt/tianyi/comfy-0185:/opt/tianyi/comfy-ltx-video:/workspace)
        shift
        ;;
    --comfy-0185|--flux-schnell-dev-fp8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/ComfyUI-0.18.5:/opt/tianyi/comfy-0185:/opt/tianyi/comfy-ltx-video:/workspace)
        shift
        ;;
    --animesharp-v4)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/animesharp-v4/spandrel:/opt/ComfyUI-0.18.5:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --ambientmix)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_MLU_WAN_SDPA_ADAPTIVE=1 -e PYTHONPATH=/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --aura-sr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/aura-sr:/workspace -e HOME=/hf-cache)
        shift
        ;;
    --vec2face)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/vec2face:/opt/tianyi/diffbir-v1/deps:/workspace)
        shift
        ;;
    --laikadream)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/laikadream:/workspace)
        shift
        ;;
    --fastgan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/fastgan:/workspace)
        shift
        ;;
    --keras-lowlight|--wgan-graphs)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TF_CPP_MIN_LOG_LEVEL=2
            -e PYTHONPATH=/opt/tianyi/maxim-export:/opt/tianyi/comfy-ltx:/workspace)
        if [ "$1" = --wgan-graphs ]; then
            runtime+=(-e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        shift
        ;;
    --nitro-e)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/nitro-e:/opt/tianyi/nitro-e/deps:/opt/tianyi/imgedit:/opt/tianyi/kairos/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --ldm3d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --ldm3d-sr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/ldm3d-sr:/opt/tianyi/div2k-dat:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --deepfloyd-if)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/deepfloyd-if:/opt/tianyi/div2k-dat:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --icedit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/icedit/icedit:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --flux-lora-fused)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/flux-lora-fused:/workspace)
        shift
        ;;
    --flux-lora-bf16)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        shift
        ;;
    --3dtopia)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/3dtopia:/opt/tianyi/video-encoder:/opt/tianyi/sd-image-conditioned:/opt/tianyi/triposr/deps:/opt/tianyi/mvsplat/deps:/workspace)
        shift
        ;;
    --shap-e)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/shap-e:/workspace)
        shift
        ;;
    --worldgen)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4)
        shift
        ;;
    --jasper-flux-upscaler)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/div2k-dat:/opt/tianyi/diffusers039-text:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --flux-control-dev)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/comfy-ltx:/opt/tianyi/wan-s2v-deps:/opt/tianyi/image-gen-aux/src:/workspace
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g -e TRITON_CACHE_DIR=/triton-cache)
        shift
        ;;
    --flux2-small-decoder)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/div2k-dat:/opt/tianyi/diffusers039-text:/workspace
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        shift
        ;;
    --emu35-vision-tokenizer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/emu35:/opt/tianyi/renderformer/deps:/workspace)
        shift
        ;;
    --stereopilot)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/stereopilot:/opt/tianyi/stereopilot/deps:/opt/tianyi/fastvideo/deps:/opt/tianyi/omniconsistency/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --stereopilot-score)
        devices=()
        runtime=(--network host
            -e PYTHONPATH=/opt/tianyi/stereopilot/deps:/opt/tianyi/fastvideo/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --merlin)
        runtime=(--network host --entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/merlin:/opt/tianyi/nv-generate/deps:/opt/tianyi/cosmos-h-surgical/deps:/opt/tianyi/cosmos-predict2:/workspace)
        shift
        ;;
    --gigatime)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/gigatime:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --gigatime-score)
        devices=()
        runtime=(--network host -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/mast3r/deps:/opt/tianyi/triposg/deps:/workspace)
        shift
        ;;
    --sat3dgen)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/sat3dgen:/opt/tianyi/diffusers040:/opt/tianyi/liveportrait/deps:/opt/tianyi/triposg/deps:/workspace)
        shift
        ;;
    --sat3dgen-score)
        devices=()
        runtime=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e MPLBACKEND=Agg
            -e PYTHONPATH=/opt/tianyi/sat3dgen:/opt/tianyi/triposg/deps:/opt/tianyi/raena-comfy/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/dora-render:/workspace)
        shift
        ;;
    --dino-features)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-flux2
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/parquet19:/workspace)
        shift
        ;;
    --anigan-stylegan-score)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/pool3-fid:/workspace
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        shift
        ;;
    --huggingnft)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/huggingnft:/opt/tianyi/pool3-fid:/workspace)
        shift
        ;;
    --r3gan)
        runtime=(--device "/dev/cambricon_ipcm$card" -e PYTHONPATH=/opt/tianyi/r3gan:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --whitebox-cartoonizer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/whitebox-cartoonizer:/workspace)
        shift
        ;;
    --maxim|--maxim-sidd)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/maxim:/opt/tianyi/fbanime-gan:/workspace)
        if [ "$1" = --maxim-sidd ]; then
            runtime+=(-e OMP_NUM_THREADS=6)
        fi
        shift
        ;;
    --klein-background-remove|--flux2-klein-lora)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True)
        shift
        ;;
    --raena)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/tianyi/raena-comfy
            -e PYTHONPATH=/opt/tianyi/raena-comfy/deps:/opt/tianyi/gguf017:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --imm)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imm:/opt/tianyi/pool3-fid:/workspace)
        shift
        ;;
    --projected-gan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/projected-gan:/opt/tianyi/fbanime-gan:/workspace)
        shift
        ;;
    --fbanime-gan)
        runtime=(--device "/dev/cambricon_ipcm$card" -e PYTHONPATH=/opt/tianyi/fbanime-gan:/workspace)
        shift
        ;;
    --qai-realesrgan)
        runtime=(--device "/dev/cambricon_ipcm$card" -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/fbanime-gan:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --apisr|--lama)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/fbanime-gan:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --wan-umt5)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/gguf017:/opt/tianyi/parquet19:/opt/tianyi/diffusers039-text:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --flashvsr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TRITON_CACHE_DIR=/hf-cache/triton
            -e PYTHONPATH=/opt/tianyi/flashvsr:/opt/tianyi/flashvsr/examples/WanVSR:/opt/tianyi/wan21-vae:/opt/tianyi/comfy-ltx:/opt/tianyi/imdb2/deps:/workspace)
        shift
        ;;
    --vavae)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/vavae:/opt/tianyi/pool3-fid:/opt/tianyi/parquet19:/opt/tianyi/imdb2/deps:/workspace)
        shift
        ;;
    --arm-nss)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e NSS_TARGET_DEVICE=mlu:0
            -e PYTHONPATH=/opt/tianyi/arm-nss:/workspace)
        shift
        ;;
    --medical-sr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/medical-sr:/opt/tianyi/div2k-dat:/opt/tianyi/facexlib:/opt/tianyi/imdb2/deps:/workspace)
        shift
        ;;
    --watermark-anything)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/wam:/opt/tianyi/wam/deps:/opt/tianyi/imdb2/deps:/workspace)
        shift
        ;;
    --thinksound|--thinksound-input)
        runtime=(-e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/thinksound:/opt/tianyi/thinksound/deps:/opt/tianyi/ultrashape/deps:/opt/tianyi/v-express/deps:/workspace)
        if [ "$1" = --thinksound-input ]; then
            devices=()
            runtime+=(-e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        else
            runtime+=(--shm-size 16g --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES=0 -e LD_LIBRARY_PATH=/usr/local/ffmpeg/lib:/usr/local/neuware/lib64)
        fi
        shift
        ;;
    --v-express|--v-express-cpu)
        runtime=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e NO_ALBUMENTATIONS_UPDATE=1
            -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/v-express:/opt/tianyi/v-express/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/multitalk/deps:/workspace)
        if [ "$1" = --v-express-cpu ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=
                -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2)
        fi
        shift
        ;;
    --liveportrait)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/liveportrait:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --facexlib)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/facexlib:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --xflux-581)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/xflux-controlnet:/opt/tianyi/comfy-gguf:/opt/tianyi/ltx:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --xflux-realism)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/xflux-realism:/workspace)
        shift
        ;;
    --xflux-controlnet|--xflux-lora|--xflux-036|--xflux-ip)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/xflux-controlnet:/opt/tianyi/comfy-gguf:/opt/tianyi/flux2-kv:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        if [[ $1 != --xflux-ip ]]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        if [[ $1 = --xflux-lora || $1 = --xflux-036 ]]; then
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit)
        fi
        shift
        ;;
    --prunavaed)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/prunavaed:/opt/tianyi/wan21-vae:/opt/tianyi/div2k-dat:/opt/tianyi/void/deps:/workspace)
        shift
        ;;
    --wan21-vae)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/wan21-vae:/opt/tianyi/div2k-dat:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/opt/tianyi/void/deps:/workspace)
        shift
        ;;
    --keras-espcn)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e HOME=/hf-cache)
        shift
        ;;
    --controlnet-tile|--controlnet-inpaint)
        runtime=(--device "/dev/cambricon_ipcm$card" -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --yahoo-mask)
        devices=()
        runtime=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e HOME=/tmp
            -e PYTHONPATH=/opt/tianyi/yahoo-background:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --ecomxl-inpaint|--yahoo-background)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --kolors-img2img)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --kolors-faceid-plus)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e NO_ALBUMENTATIONS_UPDATE=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/kolors-inpaint:/opt/tianyi/pid/deps:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --kolors-inpaint)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/kolors-inpaint:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --rmbg2-cpu)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/opt/tianyi/diffbir-v1/deps:/opt/tianyi/huggingnft:/workspace)
        shift
        ;;
    --sdxl-dexined)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/dexined:/opt/tianyi/dexined/deps:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --qr-sd21)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e ENABLE_FALLBACK_TO_CPU=0)
        shift
        ;;
    --qr-art)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/qr-art:/opt/tianyi/controlnet-depth:/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --mistoline-flux)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/pidinet:/opt/tianyi/comfy-ltx:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --controlnet-pidinet|--flux-union-canny)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/pidinet:/opt/tianyi/controlnet-depth:/opt/tianyi/comfy-ltx:/workspace)
        if [ "$1" = --flux-union-canny ]; then
            runtime+=(-e OMP_NUM_THREADS=4)
        fi
        shift
        ;;
    --sdxl-zoe)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/zoedepth/zoe:/opt/tianyi/comfy-ltx:/workspace
            -e TIANYI_MIDAS_SOURCE=/opt/tianyi/zoedepth/midas -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [[ -n "${TIANYI_ASSET_DIR:-}" ]]; then
            runtime+=(-v "$TIANYI_ASSET_DIR:/assets:ro")
        fi
        shift
        ;;
    --sdxl-controlnet)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/workspace -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --sdxl-base-img2img)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/flux2-kv:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/pid/deps:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --sdxl-controlnet-euler|--sd-image-variations|--sd15-img2img)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/hunyuan-video15/deps:/workspace)
        shift
        ;;
    --sd-image-conditioned)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/sd-image-conditioned:/workspace)
        shift
        ;;
    --zero123)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/stable-zero123:/opt/tianyi/zero123:/opt/tianyi/sd-image-conditioned:/workspace)
        shift
        ;;
    --dsine)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/dsine:/workspace)
        shift
        ;;
    --pixelsplat)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/pixelsplat:/opt/tianyi/pixelsplat/deps:/opt/tianyi/mvsplat/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --mvsplat)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/mvsplat:/opt/tianyi/mvsplat/deps:/workspace)
        shift
        ;;
    --musev)
        musev=/opt/tianyi/musev
        sources=$musev:$musev/MMCM:$musev/diffusers/src:$musev/controlnet_aux/src:$musev/ip-adapter
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e PYTHONPATH="$sources:$musev/deps:/opt/tianyi/video-encoder"
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=2 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        shift
        ;;
    --stable-animator)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=2 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/stable-animator:/opt/tianyi/wan22-a14b-int8:/opt/tianyi/facexlib:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --ltx-iced-insight)
        root_ltx=/opt/tianyi/ltx-iced-insight
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH="$root_ltx:$root_ltx/deps:/opt/tianyi/ip-composition:/opt/tianyi/wan22-a14b-int8:/workspace")
        shift
        ;;
    --dreamx-causal)
        root_dreamx=/opt/tianyi/dreamx-world
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="$root_dreamx/causal:$root_dreamx/causal/deps:$root_dreamx/deps:/workspace")
        shift
        ;;
    --dreamx-world)
        root_dreamx=/opt/tianyi/dreamx-world
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="$root_dreamx:$root_dreamx/deps:/workspace")
        shift
        ;;
    --omniavatar)
        source_dir=/opt/tianyi/omniavatar
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e NUMBA_CACHE_DIR=/tmp/numba -e OMNIAVATAR_SOURCE="$source_dir"
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="$source_dir:/opt/tianyi/longcat-avatar/deps:/opt/tianyi/multitalk/deps:/workspace")
        shift
        ;;
    --livetalk)
        livetalk=/opt/tianyi/livetalk
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e NUMBA_CACHE_DIR=/tmp/numba -e LIVETALK_SOURCE="$livetalk"
            -e PYTHONPATH="$livetalk:$livetalk/OmniAvatar:/opt/tianyi/dreamx-world/deps:/workspace")
        shift
        ;;
    --vbvr-ltx23)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/vbvr-ltx23:/opt/tianyi/ltx-iced-insight/deps:/opt/tianyi/instantx-flux-ip-adapter:/workspace)
        shift
        ;;
    --da3)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/da3:/opt/tianyi/da3/src:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --wav2vec2)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/mast3r/deps:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TMPDIR=/outputs)
        shift
        ;;
    --brightness-controlnet)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --ernie-image)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/ltx:/workspace)
        shift
        ;;
    --dra-ctrl)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=6
            -e PYTHONPATH=/opt/tianyi/dra-ctrl:/opt/tianyi/dra-ctrl/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --sdxs-1b)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --sd21-inversion030)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/dexined/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --sdxl-lora030)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/dexined/deps:/opt/tianyi/clear-cogvideox:/opt/tianyi/lumina-mgpt/deps:/workspace)
        shift
        ;;
    --sd15-diffusers030|--flux-lora030)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/dexined/deps:/opt/tianyi/clear-cogvideox:/workspace)
        shift
        ;;
    --pcm-sdxl)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/wuli-qwen:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --color-canny|--sdxl-lora036|--ip-composition|--mmd-036|--sd15-inpaint|--sd35-ipa|--diffusers036-tf32|--diffusers036-no-tf32|--eimis|--kontext-fused-036|--animatediff-lightning|--animatediff036|--animatediff-motion|--video-036|--f-lite|--pixelcascade128|--hdm-xut|--apple-sd2-base|--apple-sd-base)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0)
        if [ "$1" = --color-canny ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
                -e PYTHONPATH=/opt/tianyi/opencv410:/workspace)
        elif [ "$1" = --ip-composition ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                -e PYTHONPATH=/opt/tianyi/ip-composition:/workspace)
        elif [ "$1" = --video-036 ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        elif [ "$1" = --animatediff-motion ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        elif [ "$1" = --hdm-xut ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        elif [[ "$1" == --mmd-036 || "$1" == --diffusers036-no-tf32 || "$1" == --sd15-inpaint || "$1" == --sd35-ipa || "$1" == --eimis || "$1" == --f-lite || "$1" == --pixelcascade128 || "$1" == --apple-sd2-base || "$1" == --apple-sd-base ]]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        else
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        fi
        if [ "$1" = --mmd-036 ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/lightning19:/workspace)
        elif [ "$1" = --sd15-inpaint ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/flux2:/workspace)
        elif [ "$1" = --sd35-ipa ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/sd35-ipa:/workspace)
        elif [ "$1" = --eimis ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/k-diffusion:/workspace)
        elif [ "$1" = --f-lite ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/f-lite:/workspace)
        elif [ "$1" = --hdm-xut ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/hdm-xut/src:/opt/tianyi/hdm-xut/deps:/workspace
                --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=1g -e TRITON_CACHE_DIR=/triton-cache)
        elif [[ "$1" == --pixelcascade128 || "$1" == --apple-sd2-base || "$1" == --apple-sd-base ]]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/flux2:/workspace)
        elif [ "$1" = --kontext-fused-036 ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/lightx2v-wan-i2v:/workspace)
        elif [[ "$1" == --animatediff-lightning || "$1" == --animatediff036 || "$1" == --animatediff-motion || "$1" == --video-036 ]]; then
            runtime+=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
                -e PYTHONPATH=/opt/tianyi/lightx2v-wan-i2v:/opt/tianyi/video-encoder:/workspace)
        fi
        shift
        ;;
    --sdxl-watermark)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/sdxl-watermark:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --sdxl-wrong-lora)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/qwen-pruning:/workspace)
        shift
        ;;
    --sd-v1-4-original)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/lightning19:/opt/tianyi/diffusers039-text:/opt/tianyi/pid/deps:/opt/tianyi/imontage/deps:/workspace)
        shift
        ;;
    --sdxl-lora039|--sdxl-lora039-no-tf32|--diffusers039-no-tf32|--emi)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/diffusers039-text:/opt/tianyi/pid/deps:/opt/tianyi/imontage/deps:/workspace)
        if [ "$1" = --emi ]; then
            runtime+=(-e ATTN_BACKEND=sdpa -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e PYTHONPATH=/opt/tianyi/sdxl-watermark:/opt/tianyi/diffusers039-text:/opt/tianyi/pid/deps:/opt/tianyi/imontage/deps:/workspace)
        elif [ "$1" != --sdxl-lora039 ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --comfy-mochi)
        comfy=/opt/tianyi/ltx23-dev-fp8
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT="$comfy"
            -e PYTHONPATH="/opt/tianyi/ooo-anima/deps:/opt/tianyi/anima/deps:/opt/tianyi/video-encoder:$comfy:/workspace")
        shift
        ;;
    --mochi-dissolve)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/diffusers039-text:/opt/tianyi/fastvideo/deps:/workspace)
        shift
        ;;
    --fastmochi-nf4)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/fastmochi-nf4:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --zeroscope-xl|--zeroscope-xl-score)
        root_xl=/opt/tianyi/zeroscope-xl
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        if [ "$1" = --zeroscope-xl ]; then
            runtime+=(--entrypoint /torch/venv3/pytorch/bin/python
                -e PYTHONPATH="$root_xl:/opt/tianyi/diffusers019:/opt/tianyi/hotshot:/opt/tianyi/ip-composition:/workspace")
        else
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-vbench
                -e PYTHONPATH="$root_xl/judge:/opt/tianyi/cubecomposer/judge:/workspace")
        fi
        shift
        ;;
    --hotshot|--hotshot-xl)
        deps=/opt/tianyi/hotshot
        if [ "$1" = --hotshot-xl ]; then
            deps="$deps/fp16:$deps"
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="$deps:/opt/tianyi/fastvideo/deps:/workspace")
        shift
        ;;
    --omniconsistency|--flux-text)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/omniconsistency:/opt/tianyi/omniconsistency/deps:/workspace)
        if [ "$1" = --flux-text ]; then
            runtime+=(--entrypoint /bin/bash)
        fi
        shift
        ;;
    --alimama-flux-inpainting)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/alimama-flux-inpainting:/opt/tianyi/controlnet-shuffle:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --controlnet-shuffle|--controlnet-canny|--controlnet-lineart|--controlnet-scribble|--controlnet-softedge)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/controlnet-shuffle:/workspace)
        shift
        ;;
    --midas-adapter)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --t2i-adapter-canny-sdxl)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/t2i-adapter-canny-sdxl:/opt/tianyi/flux2:/opt/tianyi/comfy-ltx:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --controlnet-normalbae)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/controlnet-aux003:/opt/tianyi/controlnet-shuffle:/workspace)
        shift
        ;;
    --controlnet-seg|--controlnet-anime-lineart)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/controlnet-shuffle:/workspace)
        shift
        ;;
    --controlnet-depth|--controlnet-openpose|--sd-controlnet-canny|--sd-controlnet-hed|--sd-controlnet-mlsd|--sd-controlnet-normal|--sd-controlnet-scribble)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/controlnet-depth:/opt/tianyi/controlnet-shuffle:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --onlyflow)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/onlyflow:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/wan22-a14b-int8:/workspace)
        shift
        ;;
    --openpose)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/annotators-openpose:/workspace)
        shift
        ;;
    --omnivggt)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/omnivggt:/workspace)
        shift
        ;;
    --magicquill)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/magicquill:/opt/tianyi/magicquill/MagicQuill:/workspace)
        shift
        ;;
    --diffree)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffree:/opt/tianyi/diffree/stable_diffusion:/workspace)
        shift
        ;;
    --kiwi-edit)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/kiwi-edit:/opt/tianyi/pyav12:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e FORCE_QWENVL_VIDEO_READER=torchvision
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --pickscore)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/pyav12:/workspace -e CUDA_VISIBLE_DEVICES=
            -e MLU_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --aim)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TRITON_CACHE_DIR=/tmp/aim-triton -e PYTHONPATH=/opt/tianyi/aim:/workspace)
        shift
        ;;
    --ddpm-native|--ddpm-cifar10|--ddpm-bedroom)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        if [ "$1" = --ddpm-bedroom ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/diffusers-036:/workspace
                -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1)
        elif [ "$1" = --ddpm-cifar10 ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/diffusers-036:/workspace)
        fi
        shift
        ;;
    --ddpm|--ddpm-anime-faces|--ddpm-iris|--stable-velocity|--pool3-fid|--energy-matching)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        case "$1" in
            --ddpm) runtime+=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4) ;;
            --stable-velocity) runtime+=(-e PYTHONPATH=/opt/tianyi/stable-velocity/StableVM:/workspace) ;;
            --pool3-fid) runtime+=(-e PYTHONPATH=/opt/tianyi/pool3-fid:/workspace) ;;
            --energy-matching) runtime+=(-e PYTHONPATH=/opt/tianyi/energy-matching:/opt/tianyi/pool3-fid:/workspace
                -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0) ;;
        esac
        shift
        ;;
    --wsi-generator)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/pool3-fid:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --hunyuanworld-panorama)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/hunyuanworld-panorama:/workspace)
        shift
        ;;
    --hunyuanworld-clip)
        devices=()
        runtime=(-e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES= -e OMP_NUM_THREADS=4 -e PYTHONPATH=/workspace)
        shift
        ;;
    --clip-cpu)
        runtime=(-e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/clip-cpu:/workspace)
        shift
        ;;
    --vqgan-imagenet)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/parquet19:/workspace)
        shift
        ;;
    --rit-xl)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/rit:/opt/tianyi/rit/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --lightningdit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/lightningdit:/opt/tianyi/lumina-video/deps:/opt/tianyi/puffin/deps:/opt/tianyi/terdit/fairscale:/workspace)
        shift
        ;;
    --imagenet1000)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/parquet19:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --sit-xl-internal-guidance)
        runtime=(--entrypoint /bin/bash
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
            -e PYTHONPATH=/opt/tianyi/puffin/deps:/workspace)
        shift
        ;;
    --sit-redi-xl2)
        runtime=(--entrypoint /bin/bash
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/lumina-video/deps:/opt/tianyi/puffin/deps:/workspace)
        shift
        ;;
    --kontext-tryon)
        runtime=(--entrypoint /bin/bash
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/kontext-tryon:/opt/tianyi/facexlib:/opt/tianyi/liveportrait/deps:/opt/tianyi/apple-sharp/deps:/workspace)
        shift
        ;;
    --mar-base)
        runtime=(--entrypoint /bin/bash
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/apple-sharp/deps:/workspace)
        shift
        ;;
    --pixeldit-t2i)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/pixeldit/t2i-deps:/opt/tianyi/pixeldit:/opt/tianyi/pixeldit/t2i:/workspace)
        shift
        ;;
    --pixeldit-xl-imagenet256)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/pixeldit:/opt/tianyi/rit/deps:/workspace)
        shift
        ;;
    --facm-stage2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/facm:/opt/tianyi/puffin/deps:/opt/tianyi/diffbir-v1/deps:/opt/tianyi/terdit/fairscale:/workspace)
        shift
        ;;
    --spectral-forcing)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCHDYNAMO_DISABLE=1 -e TORCH_COMPILE_DISABLE=1
            -e PYTHONPATH=/opt/tianyi/spectral-forcing:/workspace)
        shift
        ;;
    --dip-imagenet)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/dip:/workspace)
        shift
        ;;
    --docugan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/parquet19:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --clean-fid-cpu|--clean-fid-parquet|--clean-fid-wikiart)
        devices=()
        threads=${TIANYI_CLEAN_FID_THREADS-8}
        packages=/opt/tianyi/imdb2/deps
        if [ "$1" != --clean-fid-cpu ]; then
            packages=/opt/tianyi/parquet19:/opt/tianyi/imgedit-slow:$packages
        fi
        runtime=(-e "PYTHONPATH=$packages:/workspace"
            -e MLU_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e NUMEXPR_NUM_THREADS)
        if [ -n "$threads" ]; then
            runtime+=(-e OMP_NUM_THREADS="$threads" -e MKL_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS="$threads")
        fi
        shift
        ;;
    --clean-fid)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid)
        shift
        ;;
    --mayc)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/workspace -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 -e MKL_NUM_THREADS=4)
        shift
        ;;
    --clean-fid-portraits)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid
            -e PYTHONPATH=/opt/tianyi/opencv410:/workspace)
        shift
        ;;
    --div2k-dat)
        runtime=(--device "/dev/cambricon_ipcm$card" -e PYTHONPATH=/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --portrait-spandrel)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/div2k-dat:/workspace -e HOME=/hf-cache)
        shift
        ;;
    --div2k-dat-score)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/div2k-dat:/opt/tianyi/imdb2/deps:/workspace
            -e MLU_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        shift
        ;;
    --div2k-vae|--set14-vae)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid --device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        shift
        ;;
    --sd-vae-ft-mse|--sd-vae-ft-ema)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/workspace -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        if [ "$1" = --sd-vae-ft-ema ]; then
            runtime+=(-e HOME=/hf-cache)
        fi
        shift
        ;;
    --scenedreamer|--scenedreamer-score)
        scene=/opt/tianyi/scenedreamer
        pythonpath="$scene/deps:$scene:/workspace"
        if [ "$1" = --scenedreamer-score ]; then
            pythonpath="$scene/score:$pythonpath"
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TRITON_CACHE_DIR=/tmp/triton -e MPLCONFIGDIR=/tmp/matplotlib -e PYTHONPATH="$pythonpath")
        shift
        ;;
    --shapes3d|--inception-distribution)
        runtime=(--device "/dev/cambricon_ipcm$card" -e PYTHONPATH=/opt/tianyi/comfy-gguf:/workspace
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        shift
        ;;
    --fast3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/fast3r:/opt/tianyi/fast3r/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/da3:/opt/tianyi/renderformer/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --sail-recon)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/sail-recon:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --vgg-ttt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/vgg-ttt:/opt/tianyi/dvlt/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --deepfake-ecg)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --zero123plus)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/diffusers019:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --3dtopia-xl|--3dtopia-metrics)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e PYTHONPATH=/opt/3dtopia-xl:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/triposr/deps:/opt/tianyi/wam/deps:/opt/tianyi/triposg/deps:/workspace)
        if [ "$1" = --3dtopia-metrics ]; then
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
                -e XFORMERS_DISABLED=1)
        fi
        shift
        ;;
    --vfusion3d|--jade-vfusion3d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e HOME=/hf-cache)
        if [ "$1" = --jade-vfusion3d ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/triposg/deps:/opt/tianyi/triposr/deps:/opt/tianyi/trellis2/deps:/workspace)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/vfusion3d:/opt/tianyi/triposr/deps:/opt/tianyi/trellis2/deps:/workspace)
        fi
        shift
        ;;
    --flux1-merged)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/flux1-merged:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --flax-midjourney-v4)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TIANYI_FLAX_CPU_PATH=/opt/tianyi/flax-midjourney-v4:/opt/tianyi/min-dalle/deps
            -e PYTHONPATH=/opt/tianyi/flax-midjourney-torch:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --cogview4|--trinart)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --unianimate|--unianimate-pose)
        runtime=(-e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --unianimate-pose ]; then
            devices=()
            runtime+=(-e PYTHONPATH=/opt/tianyi/unianimate:/opt/tianyi/ip-composition:/opt/tianyi/one-to-all/deps:/workspace)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e PYTHONPATH=/opt/tianyi/unianimate:/opt/tianyi/video-encoder:/opt/tianyi/ip-composition:/workspace)
        fi
        shift
        ;;
    --one-to-all-14b)
        root_ota=/opt/tianyi/one-to-all
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e PYTHONPATH="$root_ota/14b:/opt/tianyi/bernini-mlx:$root_ota/deps:/workspace"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --one-to-all-cartoon-pose|--one-to-all-cartoon-score)
        runtime=(-e PATH=/opt/tianyi/one-to-all/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        if [ "$1" = --one-to-all-cartoon-pose ]; then
            devices=()
            runtime+=(-e PYTHONPATH=/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:/workspace
                -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
        else
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-vbench
                --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
                -e MLU_VISIBLE_DEVICES=0 -e TIANYI_VBENCH_DISABLE_CUSTOM_TF32=1
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --one-to-all-pose|--one-to-all)
        runtime=(-e PYTHONPATH=/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:/workspace
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --one-to-all-pose ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        shift
        ;;
    --infiniteyou)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/infiniteyou:/opt/tianyi/infiniteyou/deps:/opt/tianyi/facexlib:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --lucy-edit|--fivebench)
        deps=/opt/tianyi/wan21-longcat:/opt/tianyi/hypermotion/deps
        if [ "$1" = --fivebench ]; then
            deps="/opt/tianyi/fivebench:$deps"
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=6 -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH="$deps:/workspace")
        shift
        ;;
    --matrix-game|--matrix-game-eval)
        runtime=(-e HOME=/tmp -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/matrix-game:/opt/tianyi/matrix-game/deps:/opt/tianyi/matrix-game/GameWorldScore:/opt/tianyi/matrix-game/GameWorldScore/GameWorld/third_party/IDM:/workspace)
        if [ "$1" = --matrix-game-eval ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --sculpt4d|--sculpt4d-eval)
        runtime=(-e HOME=/tmp -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/sculpt4d:/opt/tianyi/sculpt4d/deps:/opt/tianyi/ultrashape/deps:/workspace)
        if [ "$1" = --sculpt4d-eval ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --ultrashape)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/ultrashape:/opt/tianyi/ultrashape/deps:/workspace)
        shift
        ;;
    --hy3d-bench)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/hy3d-bench:/opt/tianyi/hunyuan3d-omni/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --hunyuan3d-omni)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/hunyuan3d-omni:/opt/tianyi/hunyuan3d-omni/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --hi3d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e U2NET_HOME=/hf-cache/u2net -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:/opt/tianyi/sd-image-conditioned:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/vidxtend/deps:/opt/tianyi/triposr/deps:/workspace)
        shift
        ;;
    --hunyuan3d2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hunyuan3d2:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --hunyuan3d21)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hunyuan3d21/hy3dshape:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --puffin)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/puffin:/opt/tianyi/puffin/deps:/opt/tianyi/mmlu-tr451:/opt/tianyi/kairos/deps:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --meshanything|--meshanything-v2)
        mesh_dir=/opt/tianyi/${1#--}
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_DISABLE_TRANSFORMER_ENGINE=1
            -e PYTHONPATH="$mesh_dir:/opt/tianyi/meshanything-v2/deps:/opt/tianyi/mapanything/deps:/workspace")
        shift
        ;;
    --vggsfm)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e OMP_NUM_THREADS=4
            -e MPLBACKEND=Agg -e PYTHONPATH=/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --isotropic3d|--isotropic3d-data)
        iso=/opt/tianyi/isotropic3d
        runtime=(-e PYTHONPATH="/workspace:$iso:$iso/deps" -e OPENBLAS_NUM_THREADS=1)
        if [[ $1 == --isotropic3d ]]; then
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e ENABLE_FALLBACK_TO_CPU=0
                -e ENABLE_MLU_FAIL_FALLBACK=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True)
        else
            devices=()
            runtime+=(-e OMP_NUM_THREADS=4 -e HOME=/hf-cache -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --direct3d-s2)
        direct3d=/opt/tianyi/direct3d-s2
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FAST=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH="/workspace:$direct3d:$direct3d/deps")
        shift
        ;;
    --spar3d)
        spar3d=/opt/tianyi/stable-point-aware-3d
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FAST=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TIANYI_SPAR3D_RUNTIME=1 -e HOME=/hf-cache -e ALPHA_CLIP_PATH=/hf-cache/torch/alpha_clip
            -e PYTHONPATH="/workspace:$spar3d:$spar3d/deps:$spar3d/alphaclip:/opt/tianyi/stable-fast-3d/deps")
        shift
        ;;
    --stable-fast-3d)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/stable-fast-3d:/opt/tianyi/stable-fast-3d/deps:/opt/tianyi/triposg/deps:/opt/tianyi/pid/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --stable-fast-3d-score)
        devices=()
        runtime=(--network host -e HOME=/hf-cache -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/stable-fast-3d/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/trellis2/deps:/workspace)
        shift
        ;;
    --chronomagic-chscore)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/chronomagic/CHScore:/opt/tianyi/chronomagic/deps:/workspace)
        shift
        ;;
    --one2345)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e XFORMERS_DISABLED=1 -e MPLBACKEND=Agg -e NUMBA_CACHE_DIR=/outputs/.numba-cache
            -e PYTHONPATH=/opt/tianyi/one2345:/opt/tianyi/one2345/deps:/opt/tianyi/sd-image-conditioned:/opt/tianyi/triposr/deps:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/triposg/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --triplanegaussian)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=4
            -e NUMBA_CACHE_DIR=/outputs/.numba-cache -e MPLBACKEND=Agg
            -e PYTHONPATH=/opt/tianyi/triplanegaussian:/opt/tianyi/triplanegaussian/point-e:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/triposg/deps:/opt/tianyi/pid/deps:/opt/tianyi/meshcoder/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --triplanegaussian-score)
        devices=()
        runtime=(--network host -e HOME=/hf-cache -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/trellis2/deps:/workspace)
        shift
        ;;
    --partcrafter)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/partcrafter:/opt/tianyi/imgedit:/opt/tianyi/ip-composition:/opt/tianyi/triposg/deps:/workspace)
        shift
        ;;
    --triposg)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/triposg:/opt/tianyi/triposg/scripts:/opt/tianyi/triposg/deps:/opt/tianyi/pid/deps:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --step1x-i1258)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TRITON_CACHE_DIR=/outputs/.triton
            -e PYTHONPATH=/opt/tianyi/step1x-i1258:/opt/tianyi/step1x-i1258/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --step1x-final)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/step1x-final/src:/opt/tianyi/imgedit-native:/opt/tianyi/step1x-deps:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --step1x-preview)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/step1x-preview/src:/opt/tianyi/imgedit-native:/opt/tianyi/step1x-deps:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --openlrm)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/openlrm:/opt/tianyi/pid/deps:/opt/tianyi/triposr/deps:/workspace)
        shift
        ;;
    --commavq)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/commavq:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --triposf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/workspace/tianyi/platforms/MLU_590/triposf/compat:/opt/tianyi/triposf:/opt/tianyi/triposf/deps:/opt/tianyi/mapanything/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --triposr-ios)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/triposr-ios:/opt/tianyi/meshanything-v2/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --triposr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/triposr:/opt/tianyi/triposr/deps:/opt/tianyi/comfy-ltx-video:/opt/tianyi/mvsplat/deps:/workspace)
        shift
        ;;
    --hunyuanworld-mirror)
        runtime=(--entrypoint /workspace/tianyi/models/hunyuanworld_mirror/author_source.sh
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hunyuanworld-mirror:/opt/tianyi/comfy-ltx:/workspace)
        shift
        set -- --mlu590 /torch/venv3/pytorch/bin/python "$@"
        ;;
    --human3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4
            -e XFORMERS_DISABLED=1 -e PYTHONHASHSEED=42
            -e PYTHONPATH=/opt/tianyi/human3r/dinov2:/opt/tianyi/human3r:/opt/tianyi/human3r/src:/opt/tianyi/human3r/deps:/workspace)
        shift
        ;;
    --slam3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/slam3r:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --pi3)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/pi3:/opt/tianyi/vggt:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --reloc3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/reloc3r:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --mv-dust3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/mv-dust3r:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --dvlt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/dvlt/src:/opt/tianyi/dvlt/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --apple-sharp)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/apple-sharp/src:/opt/tianyi/apple-sharp:/opt/tianyi/apple-sharp/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --object-vggt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e PYTHONPATH=/opt/tianyi/object-vggt:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --en3d)
        devices=()
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            -e PATH=/opt/tianyi/en3d/blender:/usr/local/bin:/usr/bin:/bin
            -e PYTHONPATH=/opt/tianyi/en3d/lib/animation:/opt/tianyi/wan-s2v-deps:/workspace
            -e TMPDIR=/outputs)
        shift
        ;;
    --meshcoder|--meshcoder-data)
        runtime=(-e PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/meshcoder/src:/workspace)
        if [ "$1" = --meshcoder ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        else
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --dora-object-eval)
        devices=()
        runtime=(-e PYOPENGL_PLATFORM=egl -e LIBGL_ALWAYS_SOFTWARE=1
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e MLU_VISIBLE_DEVICES=
            -e PYTHONPATH=/opt/tianyi/dora-render:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --vggt-1b)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/vggt:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --lucidfusion|--lucidfusion-cpu)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e PYTHONPATH=/opt/tianyi/lucidfusion:/opt/tianyi/lucidfusion/deps:/opt/tianyi/imgedit:/opt/tianyi/zero123:/workspace)
        if [ "$1" = --lucidfusion ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        else
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --anysplat|--anysplat-cpu)
        runtime=(-e PYTHONPATH=/opt/tianyi/anysplat:/opt/tianyi/anysplat/deps:/opt/tianyi/mvsplat/deps:/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/workspace)
        if [ "$1" = --anysplat ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        else
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --streamvggt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/streamvggt/src:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --stream3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/stream3r:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --loger)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e XFORMERS_DISABLED=1
            -e PYTHONPATH=/opt/tianyi/loger:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --monst3r)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/monst3r:/opt/tianyi/mast3r/deps:/opt/tianyi/renderformer/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --align3r)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e OMP_NUM_THREADS=8 -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:/opt/tianyi/align3r/deps:/workspace)
        shift
        ;;
    --mast3r|--mast3r-data)
        runtime=(-e PYTHONPATH=/opt/tianyi/mast3r:/opt/tianyi/mast3r/deps:/workspace)
        if [ "$1" = --mast3r ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        else
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --motionstreamer|--motionstreamer-cpu)
        runtime=(-e PYTHONPATH=/opt/tianyi/motionstreamer/deps:/opt/tianyi/motionstreamer:/opt/tianyi/motionstreamer/Evaluator_272:/workspace
            -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --motionstreamer-cpu ]; then
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card")
        fi
        shift
        ;;
    --cpu-image-metrics)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        shift
        ;;
    --invsr)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/invsr/src:/opt/tianyi/invsr:/opt/tianyi/invsr/deps:/workspace
            -e OMP_NUM_THREADS=8 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --cosmos-predict2-2b-i2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/ati/deps:/opt/tianyi/cosmos-predict2:/workspace)
        shift
        ;;
    --cosmos-predict2-14b-i2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/cosmos-video2world-14b:/opt/tianyi/cosmos-predict2:/workspace)
        shift
        ;;
    --cosmos3-super)
        runtime=(--device /dev/cambricon_gdr --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/cosmos3-super:/opt/tianyi/cosmos-predict2:/workspace)
        shift
        ;;
    --cosmos-predict2)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/cosmos-predict2:/workspace
            -e TOKENIZERS_PARALLELISM=false -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --seedvr2-comfy)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/seedvr2-comfy:/opt/tianyi/seedvr2-comfy/deps:/workspace)
        shift
        ;;
    --seedvr2-comfy-video)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e HOME=/hf-cache
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/seedvr2-comfy/video-deps:/opt/tianyi/seedvr2-comfy:/opt/tianyi/seedvr2-comfy/deps:/opt/tianyi/imdb2/deps:/workspace)
        shift
        ;;
    --seedvr2-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/seedvr2/deps:/opt/tianyi/seedvr2:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --seedvr2-1p4b)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_SEEDVR2=1 -e TIANYI_MLU_LTX_CNNL_TF32=1)
        shift
        ;;
    --diffbir-v1)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/diffbir-v1/deps:/opt/tianyi/diffbir-v1:/workspace)
        shift
        ;;
    --michelangelo)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/michelangelo/deps:/opt/tianyi/michelangelo:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --digit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e PYTHONPATH=/opt/tianyi/digit/deps:/opt/tianyi/digit:/workspace)
        shift
        ;;
    --pixnerd)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/pixnerd/deps:/opt/tianyi/pixnerd:/workspace
            -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1)
        shift
        ;;
    --steadydancer-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/steadydancer-gguf/deps:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --multitalk)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score --device "/dev/cambricon_ipcm$card"
            --device /dev/cambricon_gdr -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/multitalk/deps:/opt/tianyi/multitalk:/opt/tianyi/hdtf-syncnet:/workspace)
        shift
        ;;
    --soulx-flashhead)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e FLASHHEAD_SOURCE=/opt/tianyi/soulx-flashhead
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/multitalk/bin/ffmpeg
            -e PYTHONPATH=/opt/tianyi/soulx-flashhead/deps:/opt/tianyi/soulx-flashhead:/opt/tianyi/imgedit:/opt/tianyi/flux2:/opt/tianyi/multitalk/deps:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --soulx-flashtalk)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1
            -e FLASHTALK_SOURCE=/opt/tianyi/soulx-flashtalk
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/multitalk/bin/ffmpeg
            -e PYTHONPATH=/opt/tianyi/soulx-flashtalk:/opt/tianyi/multitalk/deps:/opt/tianyi/imgedit:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --latentsync)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/latentsync:/opt/tianyi/latentsync/deps:/opt/tianyi/multitalk/deps:/opt/tianyi/invsr/deps:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --meissonic)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/meissonic:/workspace)
        shift
        ;;
    --stream-diffvsr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/stream-diffvsr:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --motioncrafter)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/motioncrafter:/opt/tianyi/imgedit:/opt/tianyi/flux2:/opt/tianyi/comfy-ltx:/opt/tianyi/kiwi-edit:/workspace)
        shift
        ;;
    --sparsectrl-scribble)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/dexined/deps:/opt/tianyi/comfy-ltx:/workspace
            -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --motif-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" -e MLU_VISIBLE_DEVICES=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/motif-gguf:/opt/tianyi/diffusers040:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/video-encoder:/opt/tianyi/ltx:/workspace)
        shift
        ;;
    --motif-video)
        runtime=(--device "/dev/cambricon_ipcm$card" -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e PYTHONPATH=/opt/tianyi/diffusers040:/workspace
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/ffmpeg42/bin/ffmpeg)
        shift
        ;;
    --fibo-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e PYTHONPATH=/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --longcat-image)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6
            -e PYTHONPATH=/opt/tianyi/diffusers040:/opt/tianyi/qwen-pruning:/workspace)
        shift
        ;;
    --longcat-image-offload)
        runtime=(--device "/dev/cambricon_ipcm$card" -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --longcat-image-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/longcat-image-native:/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --alayaworld|--morphic-frames-to-video|--wan22-animate)
        IFS=, read -r -a cards <<< "${MLU_CARDS:-0,1,2,3}"
        if [ "${#cards[@]}" -ne 4 ]; then
            echo "${1#--} requires four cards" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        for rank in 0 1 2 3; do
            ordinal=${cards[rank]}
            if [[ ! $ordinal =~ ^(0|[1-9][0-9]*)$ || " ${cards[*]:0:rank} " == *" $ordinal "* ]]; then
                echo "MLU_CARDS must contain four distinct card indices" >&2
                exit 2
            fi
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$rank"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$rank")
        done
        runtime=(-e MLU_VISIBLE_DEVICES=0,1,2,3 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        if [ "$1" = --wan22-animate ]; then
            animate=/opt/tianyi/wan22-animate
            runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
                -e MLU_VISIBLE_DEVICES=0,1,2,3 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e FAST=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
                -e PYTHONPATH="$animate/deps:$animate:$animate/wan/modules/animate/preprocess:/workspace"
                -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/ffmpeg71/bin/ffmpeg
                -e FFMPEG_BINARY=/opt/tianyi/ffmpeg71/bin/ffmpeg
                -e PATH=/opt/tianyi/ffmpeg71/bin:/usr/local/bin:/usr/bin:/bin)
        elif [ "$1" = --morphic-frames-to-video ]; then
            runtime+=(-e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/morphic:/opt/tianyi/morphic/deps:/workspace)
        else
            runtime+=(-e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false -e ALAYA_USE_FA3=0
                -e PYTHONPATH=/opt/tianyi/alayaworld/deps:/opt/tianyi/da3:/opt/tianyi/da3/src:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/video-encoder:/workspace)
        fi
        shift
        ;;
    --live-avatar|--live-avatar-score)
        runtime=(--device /dev/cambricon_gdr -e FAST=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --live-avatar ]; then
            IFS=, read -r -a cards <<< "${MLU_CARDS:-0,1,2,3}"
            if [ "${#cards[@]}" -ne 4 ]; then
                echo "Live-Avatar requires four MLU cards" >&2
                exit 2
            fi
            devices=(--device /dev/cambricon_ctl)
            for rank in 0 1 2 3; do
                ordinal=${cards[rank]}
                if [[ ! $ordinal =~ ^(0|[1-9][0-9]*)$ || " ${cards[*]:0:rank} " == *" $ordinal "* ]]; then
                    echo "MLU_CARDS must contain four distinct card indices" >&2
                    exit 2
                fi
                devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$rank"
                    --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$rank")
            done
            runtime+=(-e MLU_VISIBLE_DEVICES=0,1,2,3 -e LIVEAVATAR_DIT_FSDP_RANKS=4
                -e LIVEAVATAR_DEFER_LORA_FSDP=1 -e ENABLE_COMPILE=false -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
                -e PYTHONPATH=/opt/tianyi/live-avatar:/opt/tianyi/live-avatar/deps:/opt/tianyi/imgedit:/workspace)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" -e MLU_VISIBLE_DEVICES=0
                -e PYTHONPATH=/opt/tianyi/live-avatar/deps:/opt/tianyi/mocha/syncnet:/opt/tianyi/mocha/syncnet/deps:/workspace)
        fi
        shift
        ;;
    --longcat-avatar|--longcat-avatar-score|--longcat-avatar-data)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            -e PYTHONPATH=/opt/tianyi/longcat-avatar/deps:/opt/tianyi/longcat-avatar/syncnet:/opt/tianyi/longcat-avatar:/opt/tianyi/multitalk/deps:/workspace
            -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1)
        if [ "$1" = --longcat-avatar ]; then
            IFS=, read -r -a cards <<< "${MLU_CARDS:-0,1,2,3}"
            if [ "${#cards[@]}" -ne 4 ]; then
                echo "MLU_CARDS must contain four card indices" >&2
                exit 2
            fi
            devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
            uuids=()
            for ordinal in "${cards[@]}"; do
                if [[ ! "$ordinal" =~ ^[0-9]+$ ]]; then
                    echo "Invalid MLU card index $ordinal" >&2
                    exit 2
                fi
                uuid=$(cnmon info -c "$ordinal" | awk '/^[[:space:]]+UUID[[:space:]]*:/ {print $3}')
                if [[ ! "$uuid" =~ ^[[:xdigit:]-]{36}$ || " ${uuids[*]} " == *" $uuid "* ]]; then
                    echo "Could not identify distinct MLU card $ordinal" >&2
                    exit 2
                fi
                uuids+=("$uuid")
                devices+=(--device "/dev/cambricon_dev$ordinal" --device "/dev/cambricon_ipcm$ordinal")
            done
            visible=$(IFS=,; printf '%s' "${uuids[*]}")
            runtime+=(-e "CN_VISIBLE_DEVICES=$visible" -e "MLU_VISIBLE_DEVICES=$visible"
                -e OMP_NUM_THREADS=1 -e NUMBA_CACHE_DIR=/tmp/numba)
        elif [ "$1" = --longcat-avatar-score ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr)
        else
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        fi
        shift
        ;;
    --longcat-video)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/longcat-video/deps:/opt/tianyi/longcat-video:/workspace)
        shift
        ;;
    --kairos-pretrained)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device /dev/cambricon_gdr -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/kairos-pretrained/deps:/opt/tianyi/kairos-pretrained:/opt/tianyi/kairos/deps:/opt/tianyi/wan22-a14b-int8:/workspace
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g -e TRITON_CACHE_DIR=/triton-cache)
        shift
        ;;
    --abot-world)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/abot-world/deps:/opt/tianyi/abot-world:/workspace
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g -e TRITON_CACHE_DIR=/triton-cache)
        shift
        ;;
    --omnigen-v1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/omnigen:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --phymotion)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/phymotion/deps:/opt/tianyi/phymotion:/workspace)
        shift
        ;;
    --twinflow)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/twinflow/deps:/opt/tianyi/twinflow:/opt/tianyi/twinflow/src:/workspace)
        shift
        ;;
    --pie-layers-cpu)
        devices=()
        runtime=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONPATH=/opt/tianyi/parquet19:/workspace)
        shift
        ;;
    --qwen-image-039)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/twinflow/deps:/workspace)
        shift
        ;;
    --dmd2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/wuli-qwen:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --wuli-qwen|--z-image-peft020|--flux2-dev-peft020)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/wuli-qwen:/opt/tianyi/twinflow/deps:/workspace)
        shift
        ;;
    --nava)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/nava:/opt/tianyi/nava/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --echoshot)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/echoshot:/opt/tianyi/echoshot/deps:/opt/tianyi/instantx-flux-ip-adapter:/workspace)
        shift
        ;;
    --anyflow-far)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/anyflow:/opt/tianyi/video-encoder:/opt/tianyi/diffusers040:/opt/tianyi/anyflow/deps:/workspace)
        shift
        ;;
    --anyflow-wan)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/anyflow:/opt/tianyi/anyflow/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --postercraft)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/postercraft/deps:/workspace)
        shift
        ;;
    --flux-diffusers036)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-diffusers036:/workspace)
        shift
        ;;
    --flux-lora036)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-lora-fp16:/opt/tianyi/imgedit:/opt/tianyi/lightx2v-wan-i2v:/opt/tianyi/wan22-a14b-int8:/workspace)
        shift
        ;;
    --ditto)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/ditto:/opt/tianyi/wan22-animate/deps:/workspace)
        shift
        ;;
    --diffusers035-transformers457)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/hunyuan-video15/deps:/workspace)
        shift
        ;;
    --flux-lora039|--diffusers039-transformers457)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-lora039:/workspace)
        shift
        ;;
    --flux-lora-fp16)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e ATTN_BACKEND=sdpa
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-lora-fp16:/opt/tianyi/flux-diffusers036:/workspace)
        shift
        ;;
    --ultraflux)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/ultraflux/deps:/opt/tianyi/ultraflux:/opt/tianyi/twinflow/deps:/workspace)
        shift
        ;;
    --instructir|--imgedit-rotary-451-threads8)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
            -e TIANYI_IMGEDIT_451=1 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/instructir:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --kontext-036)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        shift
        ;;
    --uno|--uso)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/uno-uso:/opt/tianyi/diffusers039-transformers581:/workspace)
        shift
        ;;
    --kontext-tr581)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/kontext-tr581:/opt/tianyi/qwen-pruning:/opt/tianyi/diffusers039-transformers581:/workspace)
        shift
        ;;
    --z-image|--z-image-art|--z-image-037)
        deps=/opt/tianyi/diffusers040
        if [ "$1" = --z-image ]; then
            deps=/opt/tianyi/z-image:/opt/tianyi/diffusers039-transformers581
        elif [ "$1" = --z-image-037 ]; then
            deps=/opt/tianyi/diffusers037:/opt/tianyi/imgedit
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="$deps:/workspace")
        shift
        ;;
    --ponpoke-klein|--prxpixel|--prx)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers039-transformers581:/workspace)
        if [ "$1" = --prx ]; then
            runtime+=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        else
            runtime+=(-e OMP_NUM_THREADS=4)
        fi
        shift
        ;;
    --flex2-preview)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/ooo-anima/deps:/opt/tianyi/flex2-preview/comfy:/workspace)
        shift
        ;;
    --ltx-2-19b)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=16 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/ltx-audio/deps:/opt/tianyi/comfy-ltx:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --ltx-audio-reactive|--ltx2-squish)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/ltx-audio/deps:/opt/tianyi/comfy-ltx:/opt/ComfyUI-0.37:/workspace)
        if [ "$1" = --ltx2-squish ]; then
            runtime+=(-e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --kairos)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/kairos/deps:/opt/tianyi/kairos:/opt/tianyi/imgedit:/opt/tianyi/flux2:/opt/tianyi/krea2-diffsynth/deps:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g -e TRITON_CACHE_DIR=/triton-cache)
        shift
        ;;
    --tooncomposer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/tooncomposer:/workspace)
        shift
        ;;
    --terra)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TORCHAO_FORCE_SKIP_LOADING_SO_FILES=1
            -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/wan22-a14b-int8:/workspace)
        shift
        ;;
    --terra-4m)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e JAX_PLATFORMS=cpu
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/terra-orbax:/opt/tianyi/min-dalle/deps:/workspace)
        shift
        ;;
    --terra-score)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-clean-fid
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e PYTHONPATH=/opt/tianyi/usgs-terrain:/workspace)
        shift
        ;;
    --dalle-mini|--dalle-mega)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e JAX_PLATFORMS=cpu -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/dalle-mega:/opt/tianyi/min-dalle/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --flax-dalle-mini)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e JAX_PLATFORMS=cpu -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/min-dalle/deps:/opt/tianyi/diffusers039-text:/opt/tianyi/pid/deps:/opt/tianyi/imontage/deps:/workspace)
        shift
        ;;
    --segmoe)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/segmoe:/workspace)
        shift
        ;;
    --sd35-medium)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/sd35-medium:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --sd35|--qwen-image|--z-image-fp8|--z-image-sda|--flux-lora|--unidiffuser|--rinna)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --boogu-fp8)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/boogu-fp8:/opt/tianyi/boogu:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --glm-image)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/glm-image:/opt/tianyi/diffusers037:/workspace)
        shift
        ;;
    --humo)
        root_dir=/opt/tianyi/humo
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e RANK=0 -e LOCAL_RANK=0 -e WORLD_SIZE=1 -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=29771
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="$root_dir:$root_dir/humo:$root_dir/deps:/opt/tianyi/flux2-kv:/opt/tianyi/pid/deps:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/wuli-qwen:/opt/tianyi/div2k-dat:/workspace")
        shift
        ;;
    --boogu-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2-kv:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/opt/tianyi/div2k-dat:/opt/tianyi/boogu:/workspace)
        shift
        ;;
    --boogu)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/boogu:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --z-anime)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/z-anime:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --z-image-de-turbo)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e PYTHONPATH=/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --shuttle-q8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/opt/tianyi/comfy-ltx-gguf:/workspace)
        shift
        ;;
    --asymflux2-klein)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/asymflux2-klein:/opt/tianyi/imontage/deps:/workspace)
        shift
        ;;
    --z-image-lora-native|--z-image-diffusers-gguf)
        deps=/opt/tianyi/pid/deps:/opt/tianyi/imontage/deps:/workspace
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --z-image-diffusers-gguf ]; then
            deps=/opt/tianyi/gguf019:$deps
            runtime+=(-e DIFFUSERS_GGUF_CUDA_KERNELS=false -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        runtime+=(-e PYTHONPATH="$deps")
        shift
        ;;
    --z-image-sdnq)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e SDNQ_DEVICE=mlu -e SDNQ_USE_TORCH_COMPILE=0
            -e PYTHONPATH=/opt/tianyi/z-image-sdnq:/opt/tianyi/wuli-qwen:/opt/tianyi/twinflow/deps:/workspace)
        shift
        ;;
    --z-image-turbo-native)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/z-image-turbo:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --qwen-image-2512-lightning)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/qwen-image-2512-lightning:/opt/tianyi/wan-vace:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --qwen-image-group-offload)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/qwen-image-group-offload:/workspace)
        shift
        ;;
    --qwen-image-sequential)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/qwen-image-sequential:/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --qwen-image-headshotx)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/qwen-image-headshotx:/opt/tianyi/diffusers039-text:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --umo-omnigen2)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/umo-omnigen2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --vincie)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/vincie:/opt/tianyi/vincie/deps:/workspace)
        shift
        ;;
    --onereward)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/onereward:/opt/tianyi/diffusers040:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --krea2-raw)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/diffusers039-transformers581:/workspace)
        shift
        ;;
    --krea2-turbo)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/krea2-turbo:/opt/tianyi/krea2-raw:/workspace)
        shift
        ;;
    --sd35-large-onnx)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e PYTHONPATH=/opt/tianyi/triposr-ios:/opt/tianyi/diffusers039-text:/opt/tianyi/pid/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --mocha)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/mocha:/opt/tianyi/mocha/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --mocha-score)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/mocha/syncnet:/opt/tianyi/mocha/syncnet/deps:/opt/tianyi/opencv410:/opt/tianyi/wan-s2v-deps:/opt/tianyi/multitalk/deps:/workspace)
        shift
        ;;
    --allegro-t2v)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/allegro-caption:/opt/tianyi/lightx2v-wan-i2v:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --allegro-ti2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/allegro:/opt/tianyi/lightx2v-wan:/opt/tianyi/diffusers-036:/workspace)
        shift
        ;;
    --skyreels-v1-t2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/skyreels-v1-t2v:/opt/tianyi/skyreels-v1-i2v:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --skyreels-v1-i2v)
        second=${MLU_CARD2:-1}
        if [ "$card" = "$second" ]; then
            echo "SkyReels V1 requires two different MLU cards" >&2
            exit 2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --device "/dev/cambricon_dev$second:/dev/cambricon_dev1"
            --device "/dev/cambricon_ipcm$second:/dev/cambricon_ipcm1"
            -e MLU_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PARA_ATTN_FORCE_DISPATCH_TO_CUSTOM_OPS=0 -e PARA_ATTN_ALLOW_REDUCED_PRECISION_COMPUTE=0
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/skyreels-v1-i2v:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --skyreels-v2-df)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_SKYREELS_ROOT=/opt/tianyi/skyreels-v2-df
            -e PYTHONPATH=/opt/tianyi/skyreels-v2-df:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/vace-preview/deps:/workspace)
        shift
        ;;
    --skyreels-v2-i2v-14b)
        source_dir=/opt/tianyi/skyreels-v2-offload
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16
            -e TIANYI_SKYREELS_ROOT="$source_dir" -e TRITON_CACHE_DIR=/tmp/triton
            -e PYTHONPATH="$source_dir:/opt/tianyi/video-encoder:/opt/tianyi/vace-preview/deps:/workspace")
        shift
        ;;
    --skyreels-v2-i2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TIANYI_SKYREELS_ROOT=/opt/tianyi/skyreels-v2
            -e PYTHONPATH=/opt/tianyi/skyreels-v2:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/vace-preview/deps:/workspace)
        shift
        ;;
    --wan-move|--wan-move-score)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            -e PYTHONPATH=/opt/tianyi/wan-move:/opt/tianyi/skyreels-v3-a2v/deps:/opt/tianyi/multitalk/deps:/workspace
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --wan-move-score ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
                --device /dev/cambricon_gdr -e MLU_VISIBLE_DEVICES=0)
        fi
        shift
        ;;
    --mova-360p)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/mova:/workspace -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        shift
        ;;
    --skyreels-v3-a2v)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e XFORMERS_DISABLED=1
            -e PYTHONPATH=/opt/tianyi/skyreels-v3-a2v:/opt/tianyi/skyreels-v3-a2v/deps:/opt/tianyi/multitalk/deps:/workspace)
        shift
        ;;
    --skyreels-v3-score)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score
            -e PYTHONPATH=/opt/tianyi/hdtf-syncnet:/opt/tianyi/wan-s2v-deps:/opt/tianyi/multitalk/deps:/workspace)
        shift
        ;;
    --show-1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/show-1:/opt/tianyi/diffusers019:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/pid/deps:/opt/tianyi/fastvideo/deps:/workspace)
        shift
        ;;
    --hunyuan-portrait)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e XFORMERS_DISABLED=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/hunyuanportrait:/opt/tianyi/hunyuanportrait/deps:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/mvsplat/deps:/workspace)
        shift
        ;;
    --pusa-wan22|--pusa-v1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/pusa-wan22:/opt/tianyi/wan22-scat-t2v:/opt/tianyi/pid/deps:/workspace)
        if [ "$1" = --pusa-v1 ]; then
            runtime+=(-e OMP_NUM_THREADS=2 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        else
            runtime+=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        fi
        shift
        ;;
    --pyramid-flow-sd3)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e PYTHONPATH=/opt/tianyi/pyramid-flow:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/stable-velocity/StableVM:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --pyramid-flow)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/pyramid-flow:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/comfy-gguf:/opt/tianyi/wan22-scat-t2v:/opt/tianyi/stable-velocity/StableVM:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --nunchaku-sdxl)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e FAST=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/nunchaku-sdxl:/opt/tianyi/instantx-flux-ip-adapter:/workspace)
        shift
        ;;
    --nunchaku-qwen-edit-036)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/nunchaku-qwen-edit:/opt/tianyi/nunchaku-qwen-036:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --nunchaku-qwen-edit|--nunchaku-qwen-t2i)
        matmul_tf32=1
        nunchaku_deps=/opt/tianyi/qwen-controlnet-union
        if [[ "$1" == "--nunchaku-qwen-t2i" ]]; then
            matmul_tf32=0
            nunchaku_deps="$nunchaku_deps:/opt/tianyi/qwen-pruning"
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e "TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=$matmul_tf32" -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e "PYTHONPATH=/opt/tianyi/nunchaku-qwen-edit:/opt/tianyi/diffusers037:$nunchaku_deps:/opt/tianyi/comfy-gguf:/opt/tianyi/ltx:/workspace")
        shift
        ;;
    --krea2-depth-controlnet)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers040:/opt/tianyi/qwen-controlnet-union:/workspace)
        shift
        ;;
    --krea2-style)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/krea2-style:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/qwen-pruning:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --krea2-outpaint)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/krea2-edit/outpaint:/opt/tianyi/krea2-outfit:/opt/tianyi/qwen-pruning:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --krea2-reid)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/krea2-edit/reid:/opt/tianyi/qwen-pruning:/workspace)
        shift
        ;;
    --krea2-outfit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/krea2-outfit:/opt/tianyi/qwen-pruning:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --krea2-raw-lora)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/krea2-diffsynth:/opt/tianyi/diffusers040:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --krea2-diffsynth)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/krea2-diffsynth:/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --sam-segmentation)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/sam-segmentation:/workspace)
        shift
        ;;
    --meshgpt)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/meshgpt:/opt/tianyi/meshgpt/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --motionpro)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e MPLBACKEND=Agg
            -e PYTHONPATH=/opt/tianyi/motionpro:/opt/tianyi/motionpro/deps:/opt/tianyi/motionpro/tools/co-tracker:/workspace)
        shift
        ;;
    --live2diff)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/live2diff:/opt/tianyi/live2diff/deps:/workspace)
        shift
        ;;
    --voxtell|--voxtell-cpu)
        runtime=(-e PYTHONPATH=/opt/tianyi/voxtell/deps:/workspace -e OMP_NUM_THREADS=8)
        if [ "$1" = --voxtell-cpu ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        shift
        ;;
    --physx-anything|--physx-omni)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ATTN_BACKEND=sdpa -e SPARSE_BACKEND=mlu -e XFORMERS_DISABLED=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/${1#--}:/opt/tianyi/physx-deps:/opt/tianyi/imgedit:/opt/tianyi/trellis-image/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/trellis-text/deps:/workspace)
        shift
        ;;
    --trellis-image|--trellis-image-flash|--trellis-image-large)
        attention=sdpa
        tf32=1
        if [ "$1" = --trellis-image-flash ]; then
            attention=flash_attn
            tf32=0
        elif [ "$1" = --trellis-image-large ]; then
            tf32=0
        fi
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ATTN_BACKEND="$attention" -e SPARSE_BACKEND=mlu -e XFORMERS_DISABLED=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE="$tf32" -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/trellis-image:/opt/tianyi/trellis-image/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/trellis-text/deps:/workspace)
        shift
        ;;
    --trellis-text)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e ATTN_BACKEND=sdpa -e SPARSE_BACKEND=mlu -e XFORMERS_DISABLED=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/trellis-text/deps:/opt/tianyi/trellis-text:/workspace)
        shift
        ;;
    --imagedream)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imagedream:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --imagedream-pixel)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imagedream/scripts:/opt/tianyi/imagedream:/opt/tianyi/diffbir-v1/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --lgm)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/lgm:/opt/tianyi/trellis2/deps:/workspace)
        shift
        ;;
    --asasr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/asasr:/opt/tianyi/krea2-raw:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --pixal3d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ATTN_BACKEND=flash_attn -e SPARSE_CONV_BACKEND=flex_gemm
            -e HOME=/hf-cache -e FLEX_GEMM_AUTOTUNE_CACHE_PATH=/tmp/pixal3d-tuning.json
            -e PYTHONPATH=/opt/tianyi/pixal3d:/opt/tianyi/bonsai-gemlite/deps:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --trellis2-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --entrypoint /torch/venv3/pytorch/bin/python
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e HOME=/hf-cache -e PYTHONPATH=/opt/tianyi/meshcoder/deps:/opt/tianyi/trellis2/deps:/workspace)
        shift
        ;;
    --trellis2)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TRELLIS2_MLU_COMPAT=1 -e ATTN_BACKEND=sdpa -e SPARSE_ATTN_BACKEND=sdpa
            -e SPARSE_CONV_BACKEND=torch
            -e PYTHONPATH=/opt/tianyi/trellis2/deps:/opt/tianyi/trellis2:/workspace)
        shift
        ;;
    --shape-vqvae)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/shape-vqvae:/opt/tianyi/trellis2/deps:/workspace)
        shift
        ;;
    --renderformer)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/renderformer/deps:/opt/tianyi/renderformer:/opt/tianyi/renderformer/scene_processor:/workspace)
        shift
        ;;
    --renderformer-cycles)
        devices=()
        runtime=(--entrypoint /opt/tianyi/blender/blender)
        shift
        ;;
    --imontage)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imontage:/opt/tianyi/imontage/deps:/opt/tianyi/flux2-kv:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --terdit)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/terdit:/opt/tianyi/terdit/fairscale:/workspace)
        shift
        ;;
    --stylegan2-omniart)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/stylegan3-omniart:/workspace)
        shift
        ;;
    --coco-caption)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/coco-caption:/workspace)
        shift
        ;;
    --svg-t2i)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/svg-t2i:/opt/tianyi/svg-t2i/deps:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --geneval-cpu)
        devices=()
        runtime=(--network "${TIANYI_GENEVAL_NETWORK:-${network:-bridge}}" --entrypoint /usr/local/bin/tianyi-mlu-score
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e TIANYI_GENEVAL_DEVICE=cpu
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        shift
        ;;
    --score|--score-no-tf32)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score --device "/dev/cambricon_ipcm$card")
        if [ "$1" = --score-no-tf32 ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        shift
        ;;
    --map-anything)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --nextstep)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_TORCH_COMPILE=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/nextstep/deps:/workspace)
        shift
        ;;
    --blenderllm)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/mmlu-tr451:/opt/tianyi/qwen-edit-causal:/opt/tianyi/parquet19:/opt/tianyi/mmlu:/workspace)
        shift
        ;;
    --vista)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/vista/src:/opt/tianyi/vista/deps:/workspace)
        shift
        ;;
    --sv3d|--sv3d-score)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/sv3d:/opt/tianyi/sv3d/deps:/opt/tianyi/comfy-ltx:/workspace)
        if [ "$1" = --sv3d-score ]; then
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --instantir)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/instantir:/opt/tianyi/instantir/deps:/workspace)
        shift
        ;;
    --nucleus-image|--qwen-image-2512)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/qwen-pruning:/workspace)
        if [ "$1" = --qwen-image-2512 ]; then
            runtime+=(-e FAST=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4)
        fi
        shift
        ;;
    --wan-modelopt-fp8|--wan-modelopt-nvfp4)
        deps=/opt/tianyi/qwen-pruning
        if [ "$1" = --wan-modelopt-nvfp4 ]; then
            deps=/opt/tianyi/imgedit
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=$deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --mcm-t2v)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --qwen-pruning)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/qwen-pruning:/workspace)
        shift
        ;;
    --fashn-vton)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=2
            -e PYTHONPATH=/opt/tianyi/fashn-vton/src:/opt/tianyi/fashn-vton/deps:/workspace)
        shift
        ;;
    --leffa)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=2
            -e PYTHONPATH=/opt/tianyi/leffa/source:/opt/tianyi/leffa/detectron:/opt/tianyi/leffa/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --cointeract)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/cointeract/source:/opt/tianyi/cointeract/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --kdtalker)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_KDTALKER_SOURCE=/opt/tianyi/kdtalker/upstream
            -e PATH=/opt/tianyi/multitalk/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/kdtalker/deps:/opt/tianyi/hairfastgan/deps:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/multitalk/deps:/workspace)
        shift
        ;;
    --refcontrol-canny|--refcontrol-depth|--refcontrol-pose)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/controlnet-aux/src:/opt/tianyi/flux-layout:/opt/tianyi/flux2:/opt/tianyi/imgedit-slow:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --ltx097-pose)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --ltx-pose-guides)
        devices=()
        runtime=(-e AUX_ORT_PROVIDERS=CPUExecutionProvider -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/davis-pose:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/tianyi/liveportrait/deps:/opt/tianyi/mapanything/deps:/opt/tianyi/void/deps:/workspace)
        shift
        ;;
    --dwpose-cpu|--anyline-cpu)
        devices=()
        runtime=(-e AUX_ORT_PROVIDERS=CPUExecutionProvider -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/anyline/src:/opt/tianyi/comfy-ltx:/opt/tianyi/liveportrait/deps:/opt/tianyi/mapanything/deps:/opt/tianyi/void/deps:/workspace)
        shift
        ;;
    --klein-erp-4b)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FAST=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/diffusers0371:/opt/tianyi/lightx2v-wan:/opt/tianyi/imgedit-slow:/opt/tianyi/klein-erp:/workspace)
        shift
        ;;
    --klein-erp)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/klein-erp:/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --erp-projection)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            -e PYTHONPATH=/opt/tianyi/klein-erp:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --flux2-klein-fp8)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flux2-klein-fp8:/opt/tianyi/flux-layout:/opt/tianyi/qwen-edit-causal:/workspace)
        shift
        ;;
    --ref2font)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/lightx2v-wan:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --ref2font-cpu)
        devices=()
        runtime=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONPATH=/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --diroverflo-klein)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/klein-lora:/opt/tianyi/qwen-image-sequential:/workspace)
        shift
        ;;
    --klein-schematic-depth)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false -e FAST=0
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --klein-9b-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --klein-9b|--klein-9b-enhanced)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/flux2:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --klein-zoom-lora|--flux2-klein-037|--diffusers037-tr456)
        tokenizer_deps=/opt/tianyi/flux2-kv
        if [ "$1" = --diffusers037-tr456 ]; then
            tokenizer_deps=/opt/tianyi/diffusers039-text
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e "PYTHONPATH=/opt/tianyi/diffusers037:$tokenizer_deps:/opt/tianyi/flux2:/workspace")
        shift
        ;;
    --klein-0371-451|--klein-0371-456)
        deps=/opt/tianyi/imontage/deps:/opt/tianyi/imgedit
        if [ "$1" = --klein-0371-456 ]; then
            deps=/opt/tianyi/flux2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=6
            -e "PYTHONPATH=/opt/tianyi/diffusers0371:$deps:/workspace")
        shift
        ;;
    --klein-illustration-style|--klein-039-451|--klein-039-451-pillow|--lumipic-hdr)
        packages=/opt/tianyi/flux-layout:/opt/tianyi/imgedit:/opt/tianyi/flux2
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --lumipic-hdr ]; then
            packages=/opt/tianyi/lumipic:$packages
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OPENBLAS_NUM_THREADS=4 -e OPENCV_IO_ENABLE_OPENEXR=1)
        fi
        if [ "$1" = --klein-039-451-pillow ] || [ "$1" = --lumipic-hdr ]; then
            packages=/opt/tianyi/imgedit-slow:$packages
            runtime+=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        fi
        runtime+=(-e PYTHONPATH="$packages:/workspace")
        shift
        ;;
    --flux-mini)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/imgedit:/opt/tianyi/qwen-controlnet-union:/workspace)
        shift
        ;;
    --flux-layout)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/magicquill:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --lcm-img2img)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --fibo)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --pid)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e WANDB_MODE=disabled
            -e TOKENIZERS_PARALLELISM=false -e HOME=/hf-cache
            -e PYTHONPATH=/opt/tianyi/pid:/opt/tianyi/pid/deps:/opt/tianyi/div2k-dat:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --controlnet-union)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/imgedit-slow:/opt/tianyi/lightx2v-wan:/workspace)
        shift
        ;;
    --sd15-hires)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_MLU_WAN_SDPA_ADAPTIVE=1)
        shift
        ;;
    --swin2sr)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --mochi-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/mochi-native/src:/opt/tianyi/mochi-native/deps:/opt/tianyi/flux2:/workspace
            -e OMP_NUM_THREADS=4 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --ic-custom)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/ic-custom/src:/opt/tianyi/ic-custom/deps:/opt/tianyi/imgedit:/workspace
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --imgedit|--sd15-controlnet|--instruct-pix2pix)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card")
        if [ "$1" != --imgedit ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --hairfastgan|--hairfastgan-data)
        runtime=(-e PYTHONPATH=/opt/tianyi/hairfastgan:/opt/tianyi/hairfastgan/models/FeatureStyleEncoder:/opt/tianyi/hairfastgan/openai-clip:/opt/tianyi/hairfastgan/deps:/opt/tianyi/div2k-dat:/opt/tianyi/rapidata-photos:/workspace)
        if [ "$1" = --hairfastgan-data ]; then
            devices=()
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card")
        fi
        shift
        ;;
    --hairfastgan-score)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/div2k-dat:/opt/tianyi/imgedit-native:/workspace)
        shift
        ;;
    --rapidata-photos)
        runtime=(-e PYTHONPATH=/opt/tianyi/rapidata-photos:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --kontext)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/flux2:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false -e TRITON_CACHE_DIR=/triton-cache
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g)
        shift
        ;;
    --finegrain-placement)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/finegrain-placement/src:/opt/tianyi/finegrain-placement/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --ltx-video-0-9-native|--svd-native|--animatediff-native)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/wan22-scat-t2v:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --qwen3-vl-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/workspace/tianyi/platforms/MLU_590/qwen3_vl_8b_thinking_max_gguf:/workspace)
        shift
        ;;
    --gamecraft|--wbench)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        if [ "$1" = --gamecraft ]; then
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit -e CPU_OFFLOAD=1 -e DISABLE_SP=1 -e NUM_GPU=1
                -e PYTHONPATH=/opt/tianyi/gamecraft:/opt/tianyi/lightx2v-wan-i2v:/opt/tianyi/video-encoder:/workspace)
        else
            wbench=/opt/tianyi/wbench
            base="$wbench/third_party/mega-sam/base"
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e CUDA_VISIBLE_DEVICES=
                -e PYTHONPATH="/workspace/evaluation/wbench_navigation/megasam:$base/droid_slam:$base/thirdparty/lietorch:$wbench/deps:$wbench:/workspace")
        fi
        shift
        ;;
    --hy-motion)
        runtime=(--entrypoint bash
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e HY_MOTION_ROOT=/opt/tianyi/hy-motion -e NODE_PATH=/opt/tianyi/hy-render/node_modules
            -e PLAYWRIGHT_BROWSERS_PATH=/opt/tianyi/hy-render/browsers -e FORCE_QWENVL_VIDEO_READER=decord
            -e PYTHONPATH=/workspace:/opt/tianyi/hy-motion:/opt/tianyi/hy-motion/deps)
        shift
        set -- -c 'cd "$HY_MOTION_ROOT" && export PATH="/opt/tianyi/hy-render/bin:/opt/tianyi/ffmpeg44/bin:$PATH" && exec /torch/venv3/pytorch_infer/bin/python "$@"' bash "$@"
        ;;
    --sdxl-onnx)
        deps=/opt/tianyi/triposr-ios:/opt/tianyi/flux-layout:/opt/tianyi/sana-video-native/720p
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=$deps:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --sdxl-turbo-onnx)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/svd-xt-onnx:/opt/tianyi/flux-layout:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --svd-xt-onnx)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/svd-xt-onnx:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --svd040-native)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers040:/opt/tianyi/wan22-scat-t2v:/workspace)
        shift
        ;;
    --svd039-native)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/wan22-scat-t2v:/workspace)
        shift
        ;;
    --motiondirector)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/motiondirector:/opt/tianyi/motiondirector/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --cogvideox-disney-3000|--cogvideox-disney-4000)
        packages=/opt/tianyi/imgedit:/opt/tianyi/flux2
        if [ "$1" = --cogvideox-disney-4000 ]; then
            packages=/opt/tianyi/flux2-kv:/opt/tianyi/flux2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e "PYTHONPATH=/opt/tianyi/wuli-qwen:/opt/tianyi/video-encoder:/opt/tianyi/diffusers-036:$packages:/workspace")
        shift
        ;;
    --make-it-animatable)
        source_dir=/opt/tianyi/make-it-animatable
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
            -e "PYTHONPATH=$workspace/tianyi/platforms/MLU_590/make_it_animatable:$source_dir:$source_dir/deps:$source_dir/puppeteer:$workspace")
        shift
        ;;
    --reactivegwm-sf3)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TMPDIR=/outputs
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/parquet19:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/fashn-vton/deps:/opt/tianyi/wan-s2v-deps:/workspace)
        shift
        ;;
    --diffusion-as-shader)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TOKENIZERS_PARALLELISM=false -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e OPENBLAS_NUM_THREADS=6
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/diffusion-as-shader:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --swiftvr)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/swiftvr:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/triposg/deps:/workspace)
        shift
        ;;
    --granite-wxc)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/granite-wxc:/opt/tianyi/granite-wxc/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --opensora-v2)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/opensora-v2:/opt/tianyi/opensora-v2/deps:/workspace)
        shift
        ;;
    --dimensionx|--dimensionx-score)
        runtime=(-e OMP_NUM_THREADS=8 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/hunyuan3d2/deps:/workspace)
        if [ "$1" = --dimensionx-score ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0)
        fi
        shift
        ;;
    --cogvideox-canny)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/cogvideox-canny:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --videojp|--vbench-t2v-videojp)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        if [ "$1" = --videojp ]; then
            runtime+=(-e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
                -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/hunyuan3d2/deps:/workspace)
        else
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-vbench -e TIANYI_VBENCH_T2V=1 -e OPENBLAS_NUM_THREADS=8)
        fi
        shift
        ;;
    --kool-cogvideox)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/pid/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --cogvideox-native)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/qwen-edit-lightning:/opt/tianyi/diffusers039-text:/opt/tianyi/magictime/deps:/workspace)
        shift
        ;;
    --cogvideox-15-t2v|--cogvideox-15-i2v)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/cogvideox040:/opt/tianyi/wan22-scat-t2v:/workspace)
        shift
        ;;
    --i2vgen-xl)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/flux2-kv:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --cogvideox-camera-motion)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/comfy-ltx-av17:/workspace)
        shift
        ;;
    --cogvideox-i2v-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/cogvideox-i2v:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --cogvideox-fun|--cogvideox-fun-inp|--cogvideox-fun-2b-inp|--cogvideox-fun-offload)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e VIDEOX_ATTENTION_TYPE=SDPA
            -e TRITON_CACHE_DIR=/outputs/.triton)
        if [[ $1 == --cogvideox-fun-2b-inp || $1 == --cogvideox-fun-offload ]]; then
            runtime+=(-e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0 -e FAST=0
                -e PYTHONPATH=/opt/tianyi/videox-fun/inp:/opt/tianyi/videox-fun:/opt/tianyi/imgedit:/workspace)
        elif [ "$1" = --cogvideox-fun-inp ]; then
            runtime+=(-e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
                -e PYTHONPATH=/opt/tianyi/videox-fun/inp:/opt/tianyi/videox-fun:/workspace)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/videox-fun:/workspace)
        fi
        shift
        ;;
    --wan21-fun-control|--wan21-fun-1.3b-control)
        packages=/opt/tianyi/flux2
        if [ "$1" = --wan21-fun-1.3b-control ]; then
            packages=/opt/tianyi/videox-fun/control
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e VIDEOX_ATTENTION_TYPE=SDPA
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH="/opt/tianyi/videox-fun:$packages:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace")
        shift
        ;;
    --wan21-fun-pose|--wan21-fun-reward|--wan21-fun-inp|--wan21-fun-i2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/videox-fun:/opt/tianyi/flux2:/opt/tianyi/imgedit:/workspace)
        if [ "$1" = --wan21-fun-i2v ]; then
            runtime+=(-e VIDEOX_ATTENTION_TYPE=FLASH_ATTENTION -e VIDEOX_FA_VERSION=2 -e MKL_NUM_THREADS=8
                -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
                -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2)
        elif [ "$1" != --wan21-fun-pose ]; then
            runtime+=(-e VIDEOX_ATTENTION_TYPE=SDPA -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0)
        fi
        shift
        ;;
    --cat-tryoff-flux)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/cat-tryoff-flux:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --imagdressing)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/mast3r/deps:/opt/tianyi/fashn-vton/deps:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --idm-vton)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/idm-vton:/opt/tianyi/idm-vton/deps:/workspace)
        shift
        ;;
    --flux-dev-edit-v0|--imgedit-rotary-451-threads4)
        threads=8
        if [ "$1" = --imgedit-rotary-451-threads4 ]; then
            threads=4
        fi
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS="$threads" -e MKL_NUM_THREADS="$threads"
            -e TIANYI_IMGEDIT_451=1 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        shift
        ;;
    --controlnet-seg-room)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TIANYI_IMGEDIT_451=1
            -e PYTHONPATH=/opt/tianyi/seg-room:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --ltx-video-097)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/wan-vace:/opt/tianyi/lightx2v-wan:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --linum-v2)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0 -e FAST=0
            -e PYTHONPATH=/opt/tianyi/linum-v2/deps:/opt/tianyi/linum-v2:/workspace)
        shift
        ;;
    --cubecomposer|--odvista360)
        cube=/opt/tianyi/cubecomposer
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --cubecomposer ]; then
            runtime+=(--entrypoint /torch/venv3/pytorch/bin/python -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                -e PYTHONPATH="$cube:$cube/deps:/opt/tianyi/bernini-mlx:/opt/tianyi/modelscope142:/workspace")
        else
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-vbench -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6
                -e PYTHONPATH="$cube/judge:/workspace")
        fi
        shift
        ;;
    --raven)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/raven:/opt/tianyi/qwen-edit-lightning:/workspace
            -e PATH=/opt/tianyi/multitalk/bin:/usr/local/ffmpeg/bin:/usr/local/bin:/usr/bin:/bin)
        shift
        ;;
    --ltx-video-095|--wan22-unifiedreward)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/lightx2v-wan-i2v:/opt/tianyi/video-encoder:/workspace)
        if [ "$1" = --wan22-unifiedreward ]; then
            runtime+=(-e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        else
            runtime+=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --genfocus)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/genfocus:/workspace)
        shift
        ;;
    --genfocus-data)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            -e PYTHONPATH=/opt/tianyi/genfocus:/workspace)
        shift
        ;;
    --turnaround-sheet)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/comfy-gguf:/workspace)
        shift
        ;;
    --qwen-edit-skin|--imgedit-rotary-457)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/imgedit-native:/workspace)
        if [ "$1" = --qwen-edit-skin ]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        shift
        ;;
    --imgedit-stock-457)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_IMGEDIT_STOCK=1 -e TIANYI_IMGEDIT_PRECISION=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit-native:/workspace)
        shift
        ;;
    --qwen-edit-039-456|--imgedit-stock-456-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/qwen-edit-039-456:/workspace)
        if [ "$1" = --imgedit-stock-456-native ]; then
            runtime+=(-e TIANYI_IMGEDIT_STOCK=1 -e TIANYI_IMGEDIT_456=1)
        fi
        shift
        ;;
    --imgedit-stock-456)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_IMGEDIT_STOCK=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imgedit-456:/opt/tianyi/flux2:/opt/tianyi/imgedit-native:/workspace)
        shift
        ;;
    --imgedit-stock-451|--imgedit-rotary-451|--imgedit-rotary-451-original|--imgedit-rotary-451-pillow|--imgedit-rotary-451-pinned|--imgedit-rotary-451-tf32)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TIANYI_IMGEDIT_PRECISION=1 -e TIANYI_IMGEDIT_451=1
            -e TOKENIZERS_PARALLELISM=false -e TRITON_CACHE_DIR=/triton-cache
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=4g)
        if [ "$1" = --imgedit-stock-451 ]; then
            runtime+=(-e TIANYI_IMGEDIT_STOCK=1)
        elif [ "$1" = --imgedit-rotary-451-tf32 ]; then
            runtime+=(-e TIANYI_IMGEDIT_FAST=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        elif [ "$1" = --imgedit-rotary-451 ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/flux2:/workspace)
        else
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        if [ "$1" = --imgedit-rotary-451-pillow ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/imgedit-slow:/workspace)
        elif [ "$1" = --imgedit-rotary-451-pinned ]; then
            runtime+=(-e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/flux2:/workspace)
        fi
        shift
        ;;
    --imgedit-451-rotary-buffers)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TIANYI_IMGEDIT_451=1 -e TIANYI_IMGEDIT_FAST=1
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        shift
        ;;
    --imgedit-sdpa)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_IMGEDIT_SDPA=1 -e PYTHONPATH=/opt/tianyi/magicquill:/opt/tianyi/imgedit-native:/workspace)
        shift
        ;;
    --imgedit-stock|--imgedit-stock-precision|--imgedit-flash)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TIANYI_IMGEDIT_STOCK=1
            -e PYTHONPATH=/opt/tianyi/imgedit-native:/workspace
            -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        if [ "$1" = --imgedit-flash ]; then
            runtime+=(-e TIANYI_IMGEDIT_PRECISION=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        elif [ "$1" = --imgedit-stock-precision ]; then
            runtime+=(-e TIANYI_IMGEDIT_PRECISION=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --animegen|--lvd|--modelscope-long-video|--zeroscope)
        deps=/opt/tianyi/imgedit
        if [[ $1 == --lvd ]]; then
            deps=/opt/tianyi/pid/deps
            runtime+=(-e ENABLE_MLU_FAIL_FALLBACK=0 -e OPENBLAS_NUM_THREADS=4)
        fi
        runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=$deps:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --bonsai-mlx)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TRITON_CACHE_DIR=/hf-cache/triton)
        shift
        ;;
    --bonsai-gemlite)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/bonsai-gemlite:/opt/tianyi/bonsai-gemlite/deps:/workspace)
        shift
        ;;
    --nunchaku-z-image)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/nunchaku-z-image:/opt/tianyi/svdq-flux-fill:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --flux-lora-039)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/hunyuan-video15-i2v:/workspace)
        shift
        ;;
    --nunchaku-flux-v2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/nunchaku-flux-v2:/opt/tianyi/hunyuan-video15-i2v:/workspace)
        shift
        ;;
    --nunchaku-031-flux)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/svdq-flux-fill:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --svdq-flux-fill|--nunchaku-flux-fill)
        packages=/opt/tianyi/svdq-flux-fill:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/workspace
        if [ "$1" = --nunchaku-flux-fill ]; then
            packages=/opt/tianyi/nunchaku-flux-fill:$packages
        fi
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=1g -e TRITON_CACHE_DIR=/triton-cache
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TIANYI_IMGEDIT_NATIVE=1
            -e PYTHONPATH="$packages")
        shift
        ;;
    --imgedit-original|--imgedit-original-slow)
        runtime=(--device "/dev/cambricon_ipcm$card"
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=1g -e TRITON_CACHE_DIR=/triton-cache
            -e TIANYI_IMGEDIT_NATIVE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --imgedit-original-slow ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/imgedit:/workspace)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/imgedit:/workspace)
        fi
        shift
        ;;
    --flux2-bnb)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/flux2-bnb:/opt/tianyi/qwen-nf4:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --qwen-nf4)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/qwen-nf4:/opt/tianyi/pid/deps:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --firered-image-edit-1-1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/firered-quanto:/opt/tianyi/wan-vace:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --firered-image-edit-1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --vibe-image-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/vibe:/workspace)
        shift
        ;;
    --imgedit-slow|--icedit-normal|--imgedit-fa2|--imgedit-fa2-451|--imgedit-fa2-451-pillow|--imgedit-vibe-judge)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=1g -e TRITON_CACHE_DIR=/triton-cache
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --imgedit-slow ]; then
            runtime+=(-e TIANYI_IMGEDIT_SLOW=1)
        else
            runtime+=(-e TIANYI_IMGEDIT_NATIVE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        if [ "$1" = --imgedit-fa2-451 ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/flux2:/workspace)
        elif [ "$1" = --icedit-normal ]; then
            runtime+=(-e MLU_VISIBLE_DEVICES=0 -e PYTHONPATH=/opt/tianyi/anima/deps:/opt/tianyi/flux2:/workspace)
        elif [ "$1" = --imgedit-fa2-451-pillow ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/imgedit-slow:/opt/tianyi/flux2:/workspace)
        elif [ "$1" = --imgedit-vibe-judge ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/finegrain-placement/deps:/opt/tianyi/flux2:/workspace)
        fi
        shift
        ;;
    --lbm-relighting)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/lbm/src:/opt/tianyi/flux2-kv:/opt/tianyi/qwen-controlnet-union:/opt/tianyi/pid/deps:/opt/tianyi/div2k-dat:/opt/tianyi/apple-sharp/deps:/workspace)
        shift
        ;;
    --vace-preview)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/vace-preview/vace:/opt/tianyi/vace-preview:/opt/tianyi/vace-preview/deps:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --imgedit-native)
        runtime=(--device "/dev/cambricon_ipcm$card"
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=1g -e TRITON_CACHE_DIR=/triton-cache
            -e TIANYI_IMGEDIT_NATIVE=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit-native:/workspace)
        shift
        ;;
    --flux-model-offload|--stable-cascade)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e PYTHONPATH=/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --qwen-edit-lightning|--qwen-image-realism)
        matmul_tf32=1
        threads=4
        if [ "$1" = --qwen-image-realism ]; then
            matmul_tf32=0
            threads=8
        fi
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE="$matmul_tf32"
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS="$threads"
            -e PYTHONPATH=/opt/tianyi/qwen-edit-lightning:/workspace)
        shift
        ;;
    --qwen-edit-plus)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/flux2-kv:/opt/tianyi/flux2:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --yoso-delight)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/stabledelight:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --unipic2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/unipic:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --versatile-diffusion)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/versatile-diffusion:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --stablesr-turbo)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/stablesr-turbo:/opt/tianyi/stablesr-turbo/deps:/opt/tianyi/sd-image-conditioned:/opt/tianyi/diffbir-v1/deps:/workspace)
        shift
        ;;
    --qwen-edit-original)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --qwen-controlnet-union)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux-layout:/opt/tianyi/flux2:/opt/tianyi/mast3r/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --sd15-lora036)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/workspace)
        shift
        ;;
    --wan22-dual-lora)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/allegro-caption:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --dreamcube)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --entrypoint /bin/bash -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OPENCV_IO_ENABLE_OPENEXR=1 -e FAST=0 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/instantx-flux-ip-adapter:/opt/tianyi/wan-s2v-deps:/opt/tianyi/ltx-iced-insight/deps:/workspace)
        shift
        set -- /workspace/tianyi/models/dreamcube/author_source.sh \
            --patch /workspace/tianyi/platforms/MLU_590/dreamcube/geometry.patch /torch/venv3/pytorch/bin/python "$@"
        ;;
    --instantx-flux-ip)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/instantx-flux-ip-adapter:/workspace)
        shift
        ;;
    --diffusers036-tr457|--qwen-edit-036-457)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/workspace)
        if [[ $1 == --qwen-edit-036-457 ]]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        else
            runtime+=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        fi
        shift
        ;;
    --qwen-edit-instyle)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --qwen-apply-texture)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/qwen-controlnet-union:/opt/tianyi/qwen-edit-039-456:/workspace)
        shift
        ;;
    --diffusers036-tr456)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --qwen-light-restoration|--qwen-imgedit-036)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/flux2-kv:/opt/tianyi/flux2:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --qwen-edit-2511)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --deepgen-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/deepgen:/opt/tianyi/diffusers-036:/opt/tianyi/qwen-pruning:/opt/tianyi/diffusers040:/workspace)
        shift
        ;;
    --qwen-imgedit-039-457)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/qwen-controlnet-union:/opt/tianyi/flux2-kv:/opt/tianyi/pid/deps:/opt/tianyi/flux2:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --qwen-edit-2511-native|--qwen-imgedit-039)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/flux-layout:/opt/tianyi/flux2-kv:/opt/tianyi/flux2:/opt/tianyi/div2k-dat:/workspace)
        shift
        ;;
    --qwen-edit-sequential)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-flux2 --device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --qwen-edit-offload)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --turbowan|--turbowan13|--turbowan720|--turbowan22)
        source_dir=src
        if [ "$1" = --turbowan13 ]; then
            source_dir=wan13
        elif [ "$1" = --turbowan720 ]; then
            source_dir=wan720
        elif [ "$1" = --turbowan22 ]; then
            source_dir=wan22
        fi
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e "PYTHONPATH=/opt/tianyi/turbodiffusion/$source_dir/turbodiffusion:/opt/tianyi/turbodiffusion/deps:/workspace")
        if [ "$1" = --turbowan720 ]; then
            runtime+=(-e OMP_NUM_THREADS=8 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        elif [ "$1" = --turbowan22 ]; then
            runtime+=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --moviigen)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/moviigen:/workspace)
        shift
        ;;
    --wan-single-t2v)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/wan21:/workspace -e TIANYI_MLU_WAN_T2V=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        shift
        ;;
    --wan-native-t2v)
        IFS=, read -r -a cards <<< "${MLU_CARDS:-0,1}"
        if [ "${#cards[@]}" -ne 2 ]; then
            echo "MLU_CARDS must contain two card indices" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        uuids=()
        for ordinal in "${cards[@]}"; do
            if [[ ! "$ordinal" =~ ^[0-9]+$ ]]; then
                echo "Invalid MLU card index $ordinal" >&2
                exit 2
            fi
            uuid=$(cnmon info -c "$ordinal" | awk '/^[[:space:]]+UUID[[:space:]]*:/ {print $3}')
            if [[ ! "$uuid" =~ ^[[:xdigit:]-]{36}$ || " ${uuids[*]} " == *" $uuid "* ]]; then
                echo "Could not identify distinct MLU card $ordinal" >&2
                exit 2
            fi
            uuids+=("$uuid")
            devices+=(--device "/dev/cambricon_dev$ordinal" --device "/dev/cambricon_ipcm$ordinal")
        done
        visible=$(IFS=,; printf '%s' "${uuids[*]}")
        runtime=(-e "CN_VISIBLE_DEVICES=$visible" -e "MLU_VISIBLE_DEVICES=$visible"
            -e PYTHONPATH=/opt/tianyi/wan21:/workspace -e TIANYI_MLU_WAN_T2V=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --ffmpeg44)
        devices=()
        runtime=(--entrypoint /opt/tianyi/ffmpeg44/bin/ffmpeg)
        shift
        ;;
    --flashportrait)
        second=${MLU_CARD2:-1}
        if [ "$card" = "$second" ]; then
            echo "FlashPortrait requires two different MLU cards" >&2
            exit 2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --device "/dev/cambricon_dev$second:/dev/cambricon_dev1"
            --device "/dev/cambricon_ipcm$second:/dev/cambricon_ipcm1"
            -e MLU_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=1 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/flashportrait:/opt/tianyi/flashportrait/deps:/workspace)
        shift
        ;;
    --windowseat)
        second=${MLU_CARD2:-1}
        if [ "$card" = "$second" ]; then
            echo "WindowSeat requires two different MLU cards" >&2
            exit 2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            --device "/dev/cambricon_dev$second:/dev/cambricon_dev1"
            --device "/dev/cambricon_ipcm$second:/dev/cambricon_ipcm1"
            -e MLU_VISIBLE_DEVICES=0,1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/windowseat:/opt/tianyi/flux-layout:/opt/tianyi/magicquill:/opt/tianyi/zero123:/opt/tianyi/sv3d/deps:/opt/tianyi/mvsplat/deps:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --qwen-edit-dual)
        second=${MLU_CARD2:-1}
        if [ "$card" = "$second" ]; then
            echo "MLU_CARD and MLU_CARD2 must identify different cards" >&2
            exit 2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device "/dev/cambricon_dev$second:/dev/cambricon_dev1"
            --device "/dev/cambricon_ipcm$second:/dev/cambricon_ipcm1"
            -e CN_VISIBLE_DEVICES=0,1 -e MLU_VISIBLE_DEVICES=0,1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/qwen-edit-dual:/opt/tianyi/qwen-edit:/workspace)
        shift
        ;;
    --qwen-edit|--imgedit-fast)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-qwen-edit --device "/dev/cambricon_ipcm$card")
        if [ "$1" = --imgedit-fast ]; then
            runtime+=(-e TIANYI_IMGEDIT_FAST=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        else
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        fi
        shift
        ;;
    --comfy-wan-frame-export|--comfy-wan-frame-export-fp16)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_LTX_CNNL_TF32=1)
        if [ "$1" = --comfy-wan-frame-export-fp16 ]; then
            runtime+=(-e TIANYI_MLU_WAN_DEQUANTIZE_FP8=1)
        fi
        shift
        ;;
    --comfy-wan-arcshot)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx
            --device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TIANYI_MLU_LTX_CNNL_TF32=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --comfy-wan-short-i2v)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_LTX_CNNL_TF32=1 -e TIANYI_MLU_WAN_SDPA_ADAPTIVE=1
            -e TIANYI_MLU_WAN_DEQUANTIZE_FP8=1)
        shift
        ;;
    --comfy-wan-wrapper|--comfy-wan-square)
        comfy=/opt/tianyi/wan21-wrapper/ComfyUI
        runtime=(--device "/dev/cambricon_ipcm$card" -e "TIANYI_COMFY_ROOT=$comfy"
            -e "PYTHONPATH=$comfy:/opt/tianyi/comfy-ltx:/workspace"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --comfy-wan-square ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e MLU_VISIBLE_DEVICES=0)
        fi
        shift
        ;;
    --comfy-wan-camera|--comfy-wan-camera-low-vram)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_WAN_CAMERA=1 -e TIANYI_MLU_LTX_CNNL_TF32=1)
        if [ "$1" = --comfy-wan-camera-low-vram ]; then
            runtime+=(-e TIANYI_MLU_WAN_CAMERA_LOW_VRAM=1)
        fi
        shift
        ;;
    --comfy-wan-push-in)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_WAN_PUSH_IN=1)
        shift
        ;;
    --comfy-qwen-light-migration)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TIANYI_MLU_LIGHT_MIGRATION=1 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH=/opt/tianyi/flux2:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-qwen-rebalance)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_QWEN_REBALANCE=1)
        shift
        ;;
    --qwen-tryon-alpha)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/tianyi/qwen-tryon-alpha/comfy
            -e PYTHONPATH=/opt/tianyi/qwen-tryon-alpha/comfy:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --joyfox-qwen-meitu)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --ltx19-deepzoom)
        comfy=/opt/tianyi/ltx19-fp8
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TIANYI_COMFY_ROOT="$comfy" -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="$comfy:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/ooo-anima/deps:/opt/tianyi/anima/deps:/workspace")
        shift
        ;;
    --comfy-ltx-res4lyf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16 -e OPENBLAS_NUM_THREADS=16
            -e PYTHONPATH=/opt/tianyi/res4lyf/deps:/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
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
    --comfy-ltx-distilled-q6|--comfy-ltx-dev-gguf|--comfy-ltx-gguf-rope)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        if [ "$1" = --comfy-ltx-gguf-rope ]; then
            runtime+=(-e TIANYI_MLU_LTX_ROPE=1 -e TIANYI_MLU_LTX_CNNL_TF32=0
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OPENBLAS_NUM_THREADS=1)
        else
            runtime+=(-e TIANYI_MLU_LTX_CNNL_TF32=1)
        fi
        shift
        ;;
    --comfy-ltx-10eros|--comfy-ltx-quants|--comfy-hunyuan-rapid|--comfy-sulphur|--comfy-sulphur-base|--comfy-ltx-storyboard)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-video:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        if [ "$1" = --comfy-ltx-quants ]; then
            runtime+=(-e TIANYI_MLU_LTX_QUANTS=1 -e TIANYI_MLU_LTX_CNNL_TF32=1)
        elif [ "$1" = --comfy-ltx-storyboard ]; then
            runtime+=(-e TIANYI_MLU_LTX_ROPE=1 -e TIANYI_MLU_LTX_CNNL_TF32=1)
        elif [ "$1" = --comfy-sulphur-base ]; then
            runtime+=(-e TIANYI_MLU_LTX_CNNL_TF32=0)
        elif [ "$1" = --comfy-sulphur ]; then
            runtime+=(-e TIANYI_MLU_SULPHUR=1 -e TIANYI_MLU_LTX_CNNL_TF32=0)
        elif [ "$1" = --comfy-hunyuan-rapid ]; then
            runtime+=(-e TIANYI_MLU_HUNYUAN_GGUF=1 -e TIANYI_MLU_LTX_CNNL_TF32=0 -e OPENBLAS_NUM_THREADS=1)
        else
            runtime+=(-e TIANYI_MLU_LTX_CNNL_TF32=1)
        fi
        shift
        ;;
    --comfy-ltx-int4)
        comfy=/opt/tianyi/ltx23-distilled-int4
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT="$comfy" -e OPENBLAS_NUM_THREADS=1
            -e PYTHONPATH="$comfy:/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/workspace")
        shift
        ;;
    --comfy-sulphur-mlx)
        comfy=/opt/tianyi/sulphur-mlx-q4
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT="$comfy" -e TIANYI_MLU_LTX_QUANTS=1
            -e PYTHONPATH="$comfy:/opt/tianyi/comfy-ltx-video:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace")
        shift
        ;;
    --comfy-sulphur-i2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_SULPHUR_I2V=1 -e TIANYI_MLU_LTX_CNNL_TF32=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx-video:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-ltx-gguf-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TIANYI_MLU_COMFY_GGUF=1 -e TIANYI_MLU_LTX_GGUF=1 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/gguf017:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-ltx096-calcuis)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1
            -e TIANYI_MLU_CALCUIS_LTX096=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false -e NO_ALBUMENTATIONS_UPDATE=1
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-wan-sprite)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        shift
        ;;
    --fancyvideo-i2v)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/fancyvideo-i2v/deps:/opt/tianyi/fancyvideo-i2v/site:/opt/tianyi/fancyvideo-i2v:/workspace)
        shift
        ;;
    --fancyvideo)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/fancyvideo:/opt/tianyi/fancyvideo/deps:/opt/tianyi/nv-generate/deps:/workspace)
        shift
        ;;
    --wavedit|--wavedit-prepare)
        runtime=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
            -e ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4
            -e PYTHONPATH=/opt/tianyi/wavedit:/opt/tianyi/wavedit/deps:/opt/tianyi/wavedit/medicalnet:/opt/tianyi/nv-generate/deps:/workspace)
        if [ "$1" = --wavedit-prepare ]; then
            devices=()
        else
            runtime+=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e WAVEDIT_NA_BACKEND=torch -e K_DIFFUSION_USE_COMPILE=1)
        fi
        shift
        ;;
    --nv-generate)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/nv-generate:/opt/tianyi/nv-generate/deps:/opt/tianyi/nv-generate/radimagenet:/workspace)
        shift
        ;;
    --comfy-scail-preview|--comfy-scail2)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/tianyi/pig-encoder/comfy
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/gguf017:/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --scail-pose-score)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/liveportrait/deps:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --comfy-wan-s2v)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1
            -e TIANYI_MLU_WAN_S2V=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/gguf017:/opt/tianyi/wan-s2v-deps:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --wan-s2v-score|--omniavatar-score)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-score --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/longcat-avatar/syncnet:/opt/tianyi/wan-s2v-deps:/opt/tianyi/multitalk/deps:/workspace)
        if [ "$1" = --omniavatar-score ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        shift
        ;;
    --comfy-calcuis-wan)
        comfy=/opt/tianyi/calcuis-wan
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TIANYI_COMFY_ROOT="$comfy"
            -e PYTHONPATH="$comfy:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/workspace")
        shift
        ;;
    --comfy-wan-gguf-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-skyreels-i2v|--comfy-skyreels-t2v)
        deps=/opt/tianyi/comfy-ltx-control
        if [ "$1" = --comfy-skyreels-t2v ]; then
            deps=/opt/tianyi/video-encoder:$deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1 -e TIANYI_MLU_WAN_GGUF=1
            -e PYTHONPATH=$deps:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-moviigen-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_MLU_COMFY_GGUF=1 -e TIANYI_MLU_WAN_GGUF=1
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-wan-fun-control)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-wan-gguf|--comfy-wan-gguf-chunked|--comfy-wan-gguf-i2v|--comfy-wan-gguf-vace|--comfy-wan-fun-inp|--comfy-wan-gguf-fused|--comfy-wan-gguf-control)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_COMFY_GGUF=1
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        if [ "$1" != --comfy-wan-fun-inp ] && [ "$1" != --comfy-wan-gguf-control ]; then
            runtime+=(-e TIANYI_MLU_WAN_GGUF=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        case "$1" in
            --comfy-wan-gguf-control)
                runtime+=(-e TIANYI_MLU_WAN_GGUF_CONTROL=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            --comfy-wan-gguf-chunked)
                runtime+=(-e TIANYI_MLU_WAN_GGUF_CHUNKED=1)
                ;;
            --comfy-wan-gguf-i2v)
                runtime+=(-e TIANYI_MLU_WAN_GGUF_CHUNKED=1 -e TIANYI_MLU_WAN_GGUF_I2V=1
                    -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
                ;;
            --comfy-wan-gguf-fused)
                runtime+=(-e TIANYI_MLU_WAN_GGUF_FUSED=1 -e TIANYI_MLU_WAN_GGUF_I2V=1
                    -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
                ;;
            --comfy-wan-gguf-vace)
                runtime+=(-e TIANYI_MLU_WAN_GGUF_CONTIGUOUS=1 -e TIANYI_MLU_WAN_GGUF_I2V=1
                    -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            --comfy-wan-fun-inp)
                runtime+=(-e TIANYI_MLU_WAN_FUN_INP=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                    -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True)
                ;;
        esac
        shift
        ;;
    --modelscope-damo|--drex-potat1)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TMPDIR=/outputs -e MODELSCOPE_CACHE=/outputs/.modelscope
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/modelscope142:/opt/tianyi/michelangelo/deps:/opt/tianyi/mast3r/deps:/opt/tianyi/diffbir-v1/deps:/workspace)
        if [ "$1" = --drex-potat1 ]; then
            runtime+=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        else
            runtime+=(-e OMP_NUM_THREADS=4)
        fi
        shift
        ;;
    --ooo-anima|--comfy-juggernaut-z|--comfy-beyond-reality-z|--comfy-z-image-gguf|--comfy-z-image-gguf-full-load|--comfy-native-gguf|--comfy-native-gguf-full-load|--comfy-krea-hd|--comfy-scaled-ltxv|--comfy-wan-fusionix|--comfy-wan-bernini)
        deps=/opt/tianyi/ooo-anima/deps:/opt/tianyi/ooo-anima/comfy:/opt/tianyi/anima/deps:/workspace
        if [[ "$1" == --comfy-*-gguf* ]]; then
            deps=/opt/tianyi/comfy-ltx-gguf:$deps
        fi
        if [ "$1" = --comfy-wan-bernini ]; then
            deps=/opt/tianyi/video-encoder:$deps
        fi
        threads=8
        if [ "$1" = --comfy-scaled-ltxv ]; then
            deps=/opt/tianyi/imgedit-slow:$deps
            threads=2
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS="$threads"
            -e PYTHONPATH="$deps")
        if [ "$1" = --comfy-scaled-ltxv ]; then
            runtime+=(-e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2)
        fi
        if [ "$1" = --ooo-anima ]; then
            runtime+=(--network host)
        else
            cnnl_tf32=1
            if [ "$1" = --comfy-wan-bernini ]; then
                cnnl_tf32=0
            fi
            runtime+=(-e TIANYI_COMFY_ROOT=/opt/tianyi/ooo-anima/comfy
                -e TORCH_ALLOW_TF32_CNNL_OVERRIDE="$cnnl_tf32" -e TOKENIZERS_PARALLELISM=false)
            if [[ "$1" == --comfy-beyond-reality-z || "$1" == --comfy-*-gguf-full-load ]]; then
                runtime+=(-e TIANYI_MLU_COMFY_FULL_LOAD=1)
            fi
        fi
        shift
        ;;
    --flux2-iq4|--wan22-native-shards)
        flux=/opt/tianyi/flux2-iq4
        deps="$flux/deps"
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TIANYI_COMFY_ROOT="$flux/comfy")
        if [ "$1" = --wan22-native-shards ]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
            deps="$deps:/opt/tianyi/video-encoder"
        fi
        runtime+=(-e PYTHONPATH="$deps:/opt/tianyi/comfy-ltx-gguf:$flux/comfy:/opt/tianyi/anima/deps:/workspace")
        shift
        ;;
    --comfy-anima)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/anima/comfy:/opt/tianyi/anima/deps:/workspace)
        shift
        ;;
    --comfy-calcuis-hidream)
        hidream=/opt/tianyi/calcuis-hidream
        runtime=(--device "/dev/cambricon_ipcm$card" -e "TIANYI_COMFY_ROOT=$hidream/comfy"
            -e "PYTHONPATH=$hidream/comfy:$hidream/deps:/opt/tianyi/gguf017:/opt/tianyi/comfy-gguf:/workspace")
        shift
        ;;
    --comfy-flux-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_FLUX_GGUF=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-sdnq)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/sdnq:/opt/tianyi/imgedit-slow:/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --longlive2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/longlive2:/opt/tianyi/longlive2/deps:/opt/tianyi/pyav12:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --longlive-rag)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/longlive-rag/deps:/opt/tianyi/pyav12:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --vista4d)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/vista4d:/opt/tianyi/vista4d/deps:/opt/tianyi/diffusers039-text:/opt/tianyi/fastvideo/deps:/opt/tianyi/opencv410:/workspace)
        shift
        ;;
    --memflow)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=
            -e PYTHONPATH=/opt/tianyi/memflow/deps:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --comfy-lingbot-world)
        root_dir=/opt/tianyi/lingbot-world-comfy
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e "TIANYI_COMFY_ROOT=$root_dir/comfy"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e "PYTHONPATH=$root_dir/comfy:$root_dir/deps:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/diffusers-036:/opt/tianyi/video-encoder:/workspace")
        shift
        ;;
    --comfy-lingbot)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy
            -e TIANYI_MLU_COMFY_DEFAULT_PRECISION=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/opt/tianyi/pig-encoder/deps:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --comfy-klein-kv-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy
            -e TIANYI_MLU_QUANTSTACK_NO_TF32=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx-video:/opt/tianyi/imgedit:/opt/tianyi/pig-encoder/deps:/workspace)
        shift
        ;;
    --comfy-quantstack|--comfy-quantstack-no-tf32|--qwen-upscale-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/quantstack/deps:/opt/tianyi/comfy-ltx:/workspace)
        if [ "$1" = --comfy-quantstack-no-tf32 ]; then
            runtime+=(-e TIANYI_MLU_QUANTSTACK_NO_TF32=1)
        elif [ "$1" = --qwen-upscale-gguf ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        fi
        shift
        ;;
    --comfy-firered-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy -e TIANYI_MLU_QUANTSTACK_NO_TF32=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-gguf:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --joyai-image-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/opt/tianyi/joyai-image-edit:/workspace)
        shift
        ;;
    --comfy-joyai-plus)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy -e TIANYI_MLU_QUANTSTACK_NO_TF32=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --fastwan-fullattn|--fastwan-qad-taehv)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e FASTVIDEO_TARGET_PLATFORM=mlu
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TRITON_CACHE_DIR=/hf-cache/triton
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/fastwan-deps:/opt/tianyi/fastwan-fullattn:/opt/tianyi/video-encoder:/workspace)
        if [ "$1" = --fastwan-qad-taehv ]; then
            runtime+=(-e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --fastwan-qad)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e FASTVIDEO_NATIVE_MLU=1 -e FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/fastvideo/deps:/opt/tianyi/fastvideo:/workspace)
        shift
        ;;
    --comfy-chronoedit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TIANYI_MLU_WAN_GGUF=1 -e TIANYI_MLU_LTX_CNNL_TF32=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --scail2-prepare)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/scail2-sat/deps:/workspace)
        shift
        ;;
    --comfy-flux2-lcs|--pixelsmile|--scail2-sat)
        if [[ ! ${MLU_CARDS:-0,1} =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
            [[ ${BASH_REMATCH[1]} -eq ${BASH_REMATCH[2]} ]]; then
            echo "MLU_CARDS must contain two distinct card indices" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        logical=0
        for ordinal in "${BASH_REMATCH[@]:1}"; do
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$logical"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$logical")
            logical=$((logical + 1))
        done
        runtime=(-e MLU_VISIBLE_DEVICES=0,1)
        if [ "$1" = --scail2-sat ]; then
            runtime+=(--entrypoint /torch/venv3/pytorch_infer/bin/python
                -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                -e SCAIL2_COMPONENT_OFFLOAD=1 -e SCAIL2_SLICE_FULL_CHECKPOINT=1
                -e SCAIL2_CHECKPOINT_MMAP=1 -e SCAIL2_INFERENCE_NO_TRAINING_IMPORT=1
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/scail2-sat:/opt/tianyi/scail2-sat/deps:/workspace)
        elif [ "$1" = --pixelsmile ]; then
            runtime+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0
                -e PYTHONPATH=/opt/tianyi/pixelsmile/pixelsmile:/opt/tianyi/joyai-image-edit:/workspace)
        else
            runtime+=(-e TOKENIZERS_PARALLELISM=false
                -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_FLUX2_LCS=1
                -e TIANYI_MLU_LTX_CNNL_TF32=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e PYTHONPATH=/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/workspace)
        fi
        shift
        ;;
    --comfy-dreamshaper8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/ooo-anima/deps:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --animegamer)
        anime=/opt/tianyi/animegamer
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e FAST=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e DISABLE_XFORMERS=1 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
            -e PYTHONPATH="/workspace:$anime:$anime/deps:/opt/tianyi/cogvideo-sat/deps")
        shift
        ;;
    --wan-alpha-native)
        wan=/opt/tianyi/wan-alpha-v1
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e FAST=0 -e OMP_NUM_THREADS=10 -e MKL_NUM_THREADS=10
            -e IMAGEIO_FFMPEG_EXE="$wan/deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
            -e PYTHONPATH="$wan/deps:$wan:/workspace")
        shift
        ;;
    --comfy-wan-ti2v-gguf|--comfy-wan-alpha)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TOKENIZERS_PARALLELISM=false -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37)
        deps=/opt/tianyi/gguf017
        if [ "$1" = --comfy-wan-alpha ]; then
            deps=/opt/tianyi/video-encoder
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2)
        fi
        runtime+=(-e PYTHONPATH="$deps:/opt/tianyi/ltx-audio/deps:/opt/tianyi/ooo-anima/deps:/opt/tianyi/anima/deps:/opt/ComfyUI-0.37:/workspace")
        shift
        ;;
    --comfy-wan-quantstack|--comfy-wan-quantstack-i2v)
        comfy=/opt/ComfyUI-0.37
        cnnl_tf32=0
        if [ "$1" = --comfy-wan-quantstack-i2v ]; then
            comfy=/opt/tianyi/quantstack/comfy
            cnnl_tf32=1
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE="$cnnl_tf32"
            -e TIANYI_COMFY_ROOT="$comfy"
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/gguf017:/opt/tianyi/comfy-klein-base-9b-nvfp4:/opt/tianyi/ltx-audio/deps:/opt/tianyi/ooo-anima/deps:/opt/tianyi/anima/deps:"$comfy":/workspace)
        shift
        ;;
    --comfy-sd35-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e TIANYI_CITY96_GGUF=/opt/tianyi/ltx-distilled-gguf/custom_nodes/GGUF
            -e PYTHONPATH=/opt/tianyi/anima/deps:/opt/tianyi/ooo-anima/deps:/opt/tianyi/comfy-ltx-gguf:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --comfy-sd21-base|--comfy-magic-wan-image)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --comfy-klein-nvfp4)
        runtime=(--device "/dev/cambricon_ipcm$card" -e OMP_NUM_THREADS=8
            -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --comfy-klein-nvfp4-fp8|--comfy-klein-nvfp4-ieee)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/comfy-klein-nvfp4:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --comfy-klein-base-9b-nvfp4)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/comfy-klein-base-9b-nvfp4:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --comfy-sd15|--comfy-klein-9b-fp8|--comfy-klein-kv-fp8|--comfy-flux2-edit|--comfy-flux2-edit-native|--comfy-blitz-head-swap)
        deps=/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx
        if [ "$1" = --comfy-blitz-head-swap ]; then
            deps=/opt/tianyi/puffin/deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card"
            --device /dev/cambricon_gdr -e TIANYI_MLU_LTX_CNNL_TF32=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e TOKENIZERS_PARALLELISM=false -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH="$deps:/opt/ComfyUI-LTX:/workspace")
        if [[ "$1" == --comfy-flux2-edit || "$1" == --comfy-klein-9b-fp8 || "$1" == --comfy-klein-kv-fp8 ]]; then
            runtime+=(-e TIANYI_MLU_FLUX2_EDIT=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        fi
        if [ "$1" = --comfy-klein-9b-fp8 ]; then
            runtime+=(-e TIANYI_MLU_KLEIN_FP8=1 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        elif [ "$1" = --comfy-klein-kv-fp8 ]; then
            runtime+=(-e TIANYI_MLU_KLEIN_KV_FP8=1 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --comfy-qwen-2509-workflow)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TIANYI_MLU_LTX_CNNL_TF32=1
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-video:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-kontext)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --self-forcing-vace)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TIANYI_MLU_SELF_FORCING=1 -e TIANYI_MLU_LTX_CNNL_TF32=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-moefussion)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_MOEFUSSION=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --comfy-netayume)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_NETA_LUMINA=1
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/ip-composition:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-neta-lumina)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_NETA_LUMINA=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8)
        shift
        ;;
    --flux-krea-blaze)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e TIANYI_MLU_KREA_BLAZE=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        shift
        ;;
    --comfy-zeta-chroma|--comfy-spark-chroma|--chroma2-kaleidoscope|--spark-chroma-v1)
        runtime=(-e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX -e TIANYI_MLU_ZETA_CHROMA=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        if [[ "$1" == --chroma2-kaleidoscope || "$1" == --spark-chroma-v1 ]]; then
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card")
        fi
        if [ "$1" = --comfy-spark-chroma ]; then
            runtime+=(-e MLU_VISIBLE_DEVICES=0 -e TIANYI_MLU_LIGHT_MIGRATION=1)
        fi
        shift
        ;;
    --varedit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/varedit:/opt/tianyi/varedit/deps:/opt/tianyi/imgedit:/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx:/opt/tianyi/krea2-diffsynth/deps:/workspace)
        shift
        ;;
    --varedit-score)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit --device "/dev/cambricon_ipcm$card"
            -e TIANYI_IMGEDIT_451=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/comfy-gguf:/workspace)
        shift
        ;;
    --bernini-diffusers-t2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_BERNINI_T2V_MLU=1
            -e PYTHONPATH=/opt/tianyi/bernini-diffusers/t2v:/opt/tianyi/bernini-diffusers/renderer:/opt/tianyi/bernini-diffusers/veomni:/opt/tianyi/bernini-diffusers/deps:/workspace)
        shift
        ;;
    --bernini-mlx)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=4
            -e FAST=0 -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/opt/tianyi/bernini-mlx:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        shift
        ;;
    --bernini-diffusers)
        runtime=(--device "/dev/cambricon_ipcm$card" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/bernini-diffusers/renderer:/opt/tianyi/bernini-diffusers/veomni:/opt/tianyi/bernini-diffusers/deps:/workspace)
        shift
        ;;
    --bernini-r)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e PYTHONPATH=/opt/tianyi/bernini-r/comfy:/opt/tianyi/bernini-r/deps:/workspace)
        shift
        ;;
    --void)
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16
            -e MPLCONFIGDIR=/tmp/mpl -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/void:/opt/tianyi/void/deps:/opt/tianyi/mast3r/deps:/workspace)
        shift
        ;;
    --davis-relight-score)
        devices=()
        runtime=(-e PYTHONPATH=/opt/tianyi/pyav12:/opt/tianyi/sculpt4d/deps:/workspace
            -e CUDA_VISIBLE_DEVICES= -e MLU_VISIBLE_DEVICES= -e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
        shift
        ;;
    --restyle-prep)
        devices=()
        runtime=(-e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/parquet19:/opt/tianyi/comfy-ltx:/opt/tianyi/zero123:/workspace)
        shift
        ;;
    --ltx-restoration|--ltx-video-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0
            -e TIANYI_MLU_LTX_RESTORATION=1
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e PYTHONPATH=/opt/tianyi/ltx-restoration:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/diffbir-v1/deps:/workspace)
        if [ "$1" = --ltx-video-edit ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16)
        else
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1)
        fi
        shift
        ;;
    --comfy-ltx-convrot)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TIANYI_COMFY_ROOT=/opt/tianyi/int8-fast/ComfyUI
            -e PYTHONPATH=/opt/tianyi/int8-fast/ComfyUI:/opt/tianyi/int8-fast:/workspace)
        shift
        ;;
    --drbaph-ltx23-fp8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e TIANYI_COMFY_ROOT=/opt/tianyi/drbaph-ltx23-fp8
            -e PYTHONPATH=/opt/tianyi/drbaph-ltx23-fp8:/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/ip-composition:/opt/tianyi/wan22-a14b-int8:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --comfy-ltx-dev-fp8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/tianyi/ltx23-dev-fp8
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/ltx-audio/deps:/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx:/opt/tianyi/ltx23-dev-fp8:/workspace)
        shift
        ;;
    --comfy-ltx-control)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card" -e TIANYI_MLU_LTX_CONTROL=1)
        shift
        ;;
    --comfy-ltx-vr-outpaint)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT=/opt/tianyi/quantstack/comfy
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --joyai-echo)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false -e ENABLE_FALLBACK_TO_CPU=0
            -e PYTHONPATH=/opt/tianyi/joyai-echo:/opt/tianyi/comfy-ltx-av17:/workspace)
        shift
        ;;
    --joyai-echo-gguf)
        comfy=/opt/tianyi/joyai-echo-gguf/comfy
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TIANYI_COMFY_ROOT="$comfy"
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-control:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/comfy-ltx:"$comfy":/workspace)
        shift
        ;;
    --joyai-echo-surgical)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
            -e PYTHONPATH=/opt/tianyi/joyai-echo-surgical:/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-gguf:/opt/ComfyUI-0.37:/workspace)
        shift
        ;;
    --leejet-z-image)
        comfy_root=/opt/tianyi/leejet-z-image
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT="$comfy_root" -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
            -e PYTHONPATH="/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:$comfy_root:/workspace")
        shift
        ;;
    --comfy-037|--comfy-ltx-daddy|--comfy-ltx-transition|--fluffy-kontext|--z-image-turbo-aio)
        comfy_root=/opt/ComfyUI-0.37
        if [ "$1" = --fluffy-kontext ]; then
            comfy_root=/opt/tianyi/fluffy-kontext
        fi
        runtime=(--device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT="$comfy_root" -e OMP_NUM_THREADS=4
            -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1
            -e PYTHONPATH="/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:$comfy_root:/workspace")
        if [ "$1" = --comfy-ltx-daddy ]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8
                -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        elif [ "$1" = --z-image-turbo-aio ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        shift
        ;;
    --comfy-ltx098)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e VHS_USE_IMAGEIO_FFMPEG=1
            -e PYTHONPATH=/opt/tianyi/comfy-ltx098/deps:/opt/tianyi/comfy-ltx098:/workspace)
        shift
        ;;
    --comfy-ltx-colorizer|--comfy-ltx-nvfp4|--comfy-ltx-style|--comfy-ltx-detailer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TIANYI_COMFY_ROOT=/opt/ComfyUI-LTX
            -e PYTHONPATH=/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/ComfyUI-LTX:/workspace)
        if [ "$1" = --comfy-ltx-detailer ]; then
            runtime+=(-e TIANYI_MLU_LTX_INGREDIENTS=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
                -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        elif [ "$1" = --comfy-ltx-style ]; then
            runtime+=(-e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TIANYI_MLU_LTX_CNNL_TF32=1
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e ENABLE_FALLBACK_TO_CPU=0
                -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false)
        elif [ "$1" = --comfy-ltx-nvfp4 ]; then
            runtime+=(-e TIANYI_MLU_LTX_NVFP4=1 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        shift
        ;;
    --bernini-r-s2v-inputs|--vde-wordfill-inputs)
        devices=()
        runtime=(-e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --bernini-r-s2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TIANYI_COMFY_ROOT=/opt/tianyi/bernini-r-s2v/comfy -e OMP_NUM_THREADS=8
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/bin:/usr/bin:/bin
            -e PYTHONPATH=/opt/tianyi/pig-encoder/deps:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/comfy-ltx:/opt/tianyi/bernini-r-s2v/comfy:/workspace)
        shift
        ;;
    --ltx-depth-guides)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/depthcrafter:/opt/tianyi/comfy-ltx-av17:/opt/tianyi/imgedit-slow:/opt/tianyi/imgedit:/opt/tianyi/flux2:/workspace)
        shift
        ;;
    --comfy-ltx-ingredients|--comfy-ltx-depth)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-comfy-ltx --device "/dev/cambricon_ipcm$card"
            -e TIANYI_MLU_LTX_INGREDIENTS=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        shift
        ;;
    --lightx2v-wan-step)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e PLATFORM=cambricon_mlu -e SKIP_PLATFORM_CHECK=False
            -e DTYPE=BF16 -e SENSITIVE_LAYER_DTYPE=None -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache
            -e PYTHONPATH=/opt/tianyi/lightx2v-native:/opt/tianyi/video-encoder:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/lightx2v-wan:/opt/tianyi/lightx2v:/workspace)
        shift
        ;;
    --lightx2v-wan-distill|--lightx2v-wan-causal)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e DTYPE=BF16 -e SENSITIVE_LAYER_DTYPE=None -e PROFILING_DEBUG_LEVEL=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/lightx-${1#--lightx2v-wan-}:/opt/tianyi/video-encoder:/opt/tianyi/comfy-ltx-gguf:/opt/tianyi/pid/deps:/workspace)
        shift
        ;;
    --lightx2v-wan-general)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e PLATFORM=cambricon_mlu -e DTYPE=BF16 -e SENSITIVE_LAYER_DTYPE=None
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache
            -e PYTHONPATH=/opt/tianyi/lightx2v-wan:/opt/tianyi/diffusers-036:/opt/tianyi/gguf017:/opt/tianyi/lightx2v:/workspace)
        shift
        ;;
    --lightx2v|--lightx2v-wan|--lightx2v-wan-i2v|--lightx2v-wan-t2v)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-lightx2v --device "/dev/cambricon_ipcm$card"
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache)
        if [ "$1" = --lightx2v-wan ]; then
            runtime+=(-e TIANYI_MLU_LIGHTX2V_WAN=1)
        elif [ "$1" = --lightx2v-wan-i2v ]; then
            runtime+=(-e TIANYI_MLU_LIGHTX2V_WAN_I2V=1)
        elif [ "$1" = --lightx2v-wan-t2v ]; then
            runtime+=(-e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --hunyuan-video|--hunyuan-video-sdpa|--hunyuan-anime-shots|--hunyuan-video-lora)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card"
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache)
        if [[ $1 == --hunyuan-anime-shots || $1 == --hunyuan-video-lora ]]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/hunyuan-video:/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/workspace
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
                -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        elif [ "$1" = --hunyuan-video-sdpa ]; then
            runtime+=(-e PYTHONPATH=/opt/tianyi/hunyuan-video/sdpa-deps:/opt/tianyi/hunyuan-video:/opt/tianyi/imgedit:/workspace
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/hunyuan-video:/opt/tianyi/imgedit:/workspace
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True)
        fi
        shift
        ;;
    --hunyuan-video-fp8|--hunyuan-video-fp8-tp2)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=512m -e TRITON_CACHE_DIR=/triton-cache
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TOKENIZERS_PARALLELISM=false
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e IMAGEIO_FFMPEG_EXE=/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
            -e PYTHONPATH=/opt/tianyi/hunyuan-video/fp8-deps:/opt/tianyi/hunyuan-video:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        if [ "$1" = --hunyuan-video-fp8-tp2 ]; then
            if [[ ! ${MLU_CARDS:-0,1} =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
                [[ ${BASH_REMATCH[1]} -eq ${BASH_REMATCH[2]} ]]; then
                echo "MLU_CARDS must contain two distinct card indices" >&2
                exit 2
            fi
            devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
            logical=0
            for ordinal in "${BASH_REMATCH[@]:1}"; do
                devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$logical"
                    --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$logical")
                logical=$((logical + 1))
            done
            runtime+=(-e MLU_VISIBLE_DEVICES=0,1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        else
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --clear-cogvideox)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/clear-cogvideox:/opt/tianyi/kiwi-edit:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        shift
        ;;
    --hunyuan-video-diffusers038)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/wan-vace:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --hunyuan-video-diffusers)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/flux2:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --omniweaving)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e RANK=0 -e LOCAL_RANK=0 -e WORLD_SIZE=1 -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=29629
            -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false)
        omni=/opt/tianyi/omniweaving
        runtime+=(-e PYTHONPATH="$omni/deps:$omni:/workspace")
        shift
        ;;
    --cogvideo-sat)
        runtime=(--device "/dev/cambricon_ipcm$card" -e MLU_VISIBLE_DEVICES=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e MPLCONFIGDIR=/tmp/matplotlib
            -e PYTHONPATH=/opt/tianyi/cogvideo-sat/deps:/opt/tianyi/cogvideo-sat/sat:/opt/tianyi/cogvideo-sat:/workspace)
        shift
        ;;
    --hunyuanworld-voyager)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e OPENCV_IO_ENABLE_OPENEXR=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/voyager:/opt/tianyi/voyager/deps:/opt/tianyi/hunyuan-video-i2v/deps:/workspace)
        shift
        ;;
    --hunyuan-video-i2v)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/hunyuan-video-i2v/deps:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache)
        shift
        ;;
    --hunyuan-video15)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python --device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e PYTHONPATH=/opt/tianyi/hunyuan-video15/deps:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            --tmpfs /compiler-cache:rw,exec,nosuid,nodev,mode=0700,size=4g
            -e TRITON_CACHE_DIR=/compiler-cache/triton -e TORCHINDUCTOR_CACHE_DIR=/compiler-cache/inductor)
        shift
        ;;
    --comfy-qwen-edit)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false -e TIANYI_COMFY_ROOT=/opt/ComfyUI-Qwen-Edit
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/comfy-ltx:/workspace)
        shift
        ;;
    --asset-harvester)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/asset-harvester:/opt/tianyi/asset-harvester/deps:/opt/tianyi/apple-sharp/deps:/opt/tianyi/kairos/deps:/workspace)
        shift
        ;;
    --easyvolcap)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/easyvolcap:/opt/tianyi/easyvolcap/deps:/opt/tianyi/meshanything-v2/deps:/opt/tianyi/kairos/deps:/workspace)
        shift
        ;;
    --lhm)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONHASHSEED=42 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
            -e LHM_SOURCE=/opt/tianyi/lhm/source -e LHM_GFPGAN_WEIGHTS=/hf-cache/tianyi/lhm/LHM/gfpgan/weights
            -e PYTHONPATH=/opt/tianyi/lhm/support:/opt/tianyi/lhm/packages:/opt/tianyi/lhm/source:/opt/tianyi/lhm/sam2:/workspace)
        shift
        ;;
    --ip-adapter-faceid)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e NO_ALBUMENTATIONS_UPDATE=1
            -e PYTHONPATH=/opt/tianyi/pid/deps:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --storymaker)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e NO_ALBUMENTATIONS_UPDATE=1
            -e PYTHONPATH=/opt/tianyi/storymaker:/opt/tianyi/pid/deps:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --instantid)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e NO_ALBUMENTATIONS_UPDATE=1
            -e PYTHONPATH=/opt/tianyi/instantid:/opt/tianyi/diffusers039-text:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --arc2face|--arc2face-score)
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python -e NO_ALBUMENTATIONS_UPDATE=1)
        if [ "$1" = --arc2face-score ]; then
            devices=()
            runtime+=(-e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2
                -e PYTHONPATH=/opt/tianyi/facexlib:/opt/tianyi/liveportrait/deps:/workspace)
        else
            devices+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr)
            runtime+=(-e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e PYTHONPATH=/opt/tianyi/instantx-flux-ip-adapter:/opt/tianyi/svd-xt-onnx:/opt/tianyi/sculpt4d/deps:/workspace)
        fi
        shift
        ;;
    --photomaker-v1)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e NO_ALBUMENTATIONS_UPDATE=1 -e OMP_NUM_THREADS=4
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/photomaker-v1:/opt/tianyi/ip-composition:/opt/tianyi/imgedit:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --photomaker-v2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e NO_ALBUMENTATIONS_UPDATE=1 -e OMP_NUM_THREADS=4
            -e PYTHONPATH=/opt/tianyi/photomaker:/opt/tianyi/liveportrait/deps:/workspace)
        shift
        ;;
    --dreamomni2-gguf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 -e FAST=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/imgedit:/opt/tianyi/dreamomni2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --dreamomni2)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-python
            --device "/dev/cambricon_ipcm$card" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/dreamomni2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        ;;
    --qwen2vl-flux)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e PYTHONPATH=/opt/tianyi/qwen2vl-flux:/opt/tianyi/qwen2vl-flux/deps:/opt/tianyi/imgedit-slow:/workspace)
        shift
        ;;
    --lumen)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/lumen:/opt/tianyi/lumen/deps:/workspace)
        shift
        ;;
    --ecomid)
        comfy=/opt/tianyi/flex2-preview/comfy
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TIANYI_COMFY_ROOT="$comfy" -e NO_ALBUMENTATIONS_UPDATE=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_WAIT_POLICY=PASSIVE
            -e PYTHONPATH="$comfy:/opt/tianyi/ecomid:/opt/tianyi/comfy-ltx:/opt/tianyi/hi3d/deps:/opt/tianyi/facexlib:/opt/tianyi/liveportrait/deps:/workspace")
        shift
        ;;
    --anidoc)
        anidoc=/opt/tianyi/anidoc
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e MPLBACKEND=Agg
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e TIANYI_ANIDOC_SOURCE="$anidoc"
            -e PYTHONPATH="$anidoc:$anidoc/deps:/opt/tianyi/vidxtend/deps:/workspace")
        shift
        ;;
    --vidxtend)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e PYTORCH_MLU_ALLOC_CONF=expandable_segments:True
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/vidxtend/src:/opt/tianyi/vidxtend/deps:/opt/tianyi/imgedit-slow:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --temporalnet-xl)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/temporalnet-xl:/workspace
            -e PATH=/opt/tianyi/ffmpeg42/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --fixer)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/fixer/src:/opt/tianyi/fixer/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --wan22-followcam)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/diffusers0371:/opt/tianyi/cogvideox-i2v:/opt/tianyi/imontage/deps:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --wan22-kinestasis)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/lightx2v-wan:/opt/tianyi/wan22-scat-t2v:/opt/tianyi/imgedit:/workspace)
        shift
        ;;
    --alice-t2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/wan-vace:/opt/tianyi/imgedit:/opt/tianyi/fastvideo/deps:/workspace
            -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --ursa)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/ursa:/opt/tianyi/diffusers-036:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --microscopic-diffusion|--text2video-zero-anime|--text2video-zero-arcane)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --wan21-longcat-native)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/diffusers-036:/opt/tianyi/sana-video-native/deps:/workspace)
        shift
        ;;
    --wan21-longcat)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/wan21-longcat:/opt/tianyi/comfy-ltx098/deps:/workspace)
        shift
        ;;
    --wan21-i2v-480p|--vbvr-wan22)
        deps=/opt/tianyi/wan22-a14b-int8
        if [ "$1" = --vbvr-wan22 ]; then
            deps=/opt/tianyi/vbvr-wan22:/opt/tianyi/ip-composition:$deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCHAO_FORCE_SKIP_LOADING_SO_FILES=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH="$deps:/workspace")
        shift
        ;;
    --wan22-a14b-int8)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device /dev/cambricon_gdr --tmpfs /triton-cache:rw,exec,size=2g
            -e MLU_VISIBLE_DEVICES=0 -e TORCHAO_FORCE_SKIP_LOADING_SO_FILES=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TOKENIZERS_PARALLELISM=false -e TRITON_CACHE_DIR=/triton-cache
            -e PYTHONPATH=/opt/tianyi/wan22-a14b-int8/codec:/opt/tianyi/wan22-a14b-int8:/workspace)
        shift
        ;;
    --wan22-ti2v-native)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/wan22-native:/opt/tianyi/wan22-native/deps:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --wan22-ti2v-diffusers)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/wan22-ti2v-diffusers:/opt/tianyi/wan-vace:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --wan22-scat-t2v)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/wan22-scat-t2v:/opt/tianyi/wan-vace:/opt/tianyi/imgedit:/workspace
            -e TOKENIZERS_PARALLELISM=false)
        shift
        ;;
    --hidream-o1-fp8)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e FA_VERSION=auto -e USE_BF16_ROPE=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/hidream-o1-fp8:/opt/tianyi/hidream-o1-t2i:/workspace)
        shift
        ;;
    --hidream-o1|--hidream-o1-t2i)
        packages=/opt/tianyi/pid/deps:/opt/tianyi/flux2
        if [ "$1" = --hidream-o1-t2i ]; then
            packages=/opt/tianyi/hidream-o1-t2i
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e FA_VERSION=mlu -e USE_BF16_ROPE=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH="/opt/tianyi/hidream-o1:$packages:/workspace")
        shift
        ;;
    --vidtome)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/vidtome:/opt/tianyi/vidtome/deps:/workspace
            -e PATH=/opt/tianyi/ffmpeg44/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
        shift
        ;;
    --sana-wm)
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device /dev/cambricon_gdr --tmpfs /triton-cache:rw,exec,size=2g
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e SANA_WM_REFINER_FP8_STORAGE=1 -e DISABLE_XFORMERS=1 -e GDN_DISABLE_COMPILE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
            -e TRITON_CACHE_DIR=/triton-cache -e TORCHINDUCTOR_CACHE_DIR=/triton-cache/inductor
            -e PYTHONPATH=/opt/tianyi/sana-wm/compat:/opt/tianyi/sana-wm/deps:/opt/tianyi/sana-wm:/opt/tianyi/sana-video-native/deps:/workspace)
        shift
        ;;
    --sana-1024)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e FAST=0 -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e TRITON_CACHE_DIR=/tmp/triton
            -e PYTHONPATH=/opt/tianyi/sana-solver:/opt/tianyi/diffusers039-transformers581:/workspace)
        shift
        ;;
    --sana-image)
        sana_path=/opt/tianyi/sana-video-native
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=6 -e PYTHONPATH="/opt/tianyi/sana-image:$sana_path/720p:$sana_path/deps:/workspace")
        shift
        ;;
    --sana-video-native|--sana-video-native-720p)
        sana_path=/opt/tianyi/sana-video-native
        sana_pythonpath="$sana_path/deps:$sana_path:/workspace"
        if [ "$1" = --sana-video-native-720p ]; then
            sana_pythonpath="$sana_path/720p:$sana_pythonpath"
        fi
        runtime=(--network host --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TOKENIZERS_PARALLELISM=false
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH="$sana_pythonpath")
        shift
        ;;
    --sana-video|--sana-video-480p)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        if [ "$1" = --sana-video-480p ]; then
            runtime+=(--network host -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/sana-video:/workspace)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/sana-video:/workspace)
        fi
        shift
        ;;
    --zipmo|--zipmo-cpu)
        runtime=(-e PYTHONPATH=/opt/tianyi/zipmo:/opt/tianyi/zipmo/deps:/workspace)
        if [ "$1" = --zipmo ]; then
            runtime+=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
                -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=1
                -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0)
        else
            devices=()
        fi
        shift
        ;;
    --krea-modular)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/krea_modular:/opt/tianyi/imontage/deps:/opt/tianyi/imgedit:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --spatialedit|--krea-realtime|--chroma-flash)
        if [[ ! ${MLU_CARDS:-0,1} =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
            [[ ${BASH_REMATCH[1]} -eq ${BASH_REMATCH[2]} ]]; then
            echo "MLU_CARDS must contain two distinct card indices" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl)
        logical=0
        for ordinal in "${BASH_REMATCH[@]:1}"; do
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$logical"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$logical")
            logical=$((logical + 1))
        done
        runtime=(-e MLU_VISIBLE_DEVICES=0,1 -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        if [ "$1" = --chroma-flash ]; then
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit -e OMP_NUM_THREADS=6)
        elif [ "$1" = --krea-realtime ]; then
            devices+=(--device /dev/cambricon_gdr)
            runtime+=(--tmpfs /krea-compile:rw,exec,nosuid,nodev,mode=1777,size=8g
                -e CC=/usr/bin/cc -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e TMPDIR=/krea-compile/tmp -e TRITON_CACHE_DIR=/krea-compile/triton
                -e TORCHINDUCTOR_CACHE_DIR=/krea-compile/inductor
                -e PYTHONPATH=/opt/tianyi/krea-realtime/deps:/opt/tianyi/imgedit:/opt/tianyi/comfy-ltx-av17:/workspace)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/spatialedit:/opt/tianyi/spatialedit/deps:/opt/tianyi/imgedit:/workspace)
        fi
        shift
        ;;
    --pmrf)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=8 -e PYTHONPATH=/opt/tianyi/pmrf/deps:/opt/tianyi/pmrf:/workspace)
        shift
        ;;
    --lumina-next|--lumina-next-sft)
        deps=/opt/tianyi/lumina-next
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device /dev/cambricon_gdr -e MLU_VISIBLE_DEVICES=0
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
        if [ "$1" = --lumina-next-sft ]; then
            deps=$deps:/opt/tianyi/imgedit
            runtime+=(-e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        fi
        runtime+=(-e PYTHONPATH="$deps:/workspace")
        shift
        ;;
    --lumina-mgpt|--cosmos-predict2-14b|--wan-dancer)
        if [[ ! ${MLU_CARDS:-0,1} =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
            [[ ${BASH_REMATCH[1]} -eq ${BASH_REMATCH[2]} ]]; then
            echo "MLU_CARDS must contain two distinct card indices" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        logical=0
        for ordinal in "${BASH_REMATCH[@]:1}"; do
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$logical"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$logical")
            logical=$((logical + 1))
        done
        runtime=(-e MLU_VISIBLE_DEVICES=0,1 -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1)
        if [ "$1" = --wan-dancer ]; then
            dancer=/opt/tianyi/wan-dancer
            # Keep the shared two-stage driver and replace its CUDA worker inside this container.
            runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
                -v "$root/tianyi/platforms/MLU_590/wan_dancer/infer.py:$workspace/tianyi/models/wan_dancer/generate.py:ro"
                -e MLU_VISIBLE_DEVICES=0,1 -e CUDA_VISIBLE_DEVICES= -e FAST=0
                -e ENABLE_MLU_FAIL_FALLBACK=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                -e IMAGEIO_FFMPEG_EXE="$dancer/bin/ffmpeg"
                -e WAN_DANCER_AUDIO=/hf-cache/tianyi/wan-dancer/KPopDance_5s.wav
                -e TOKENIZERS_PARALLELISM=false -e NUMBA_CACHE_DIR=/tmp/numba
                -e PYTHONPATH="$dancer:$dancer/deps:/opt/tianyi/bernini-mlx:/opt/tianyi/humo/deps:/workspace"
                -e PATH="$dancer/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        elif [ "$1" = --cosmos-predict2-14b ]; then
            runtime+=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
                -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        else
            runtime+=(-e PYTHONPATH=/opt/tianyi/lumina-mgpt:/opt/tianyi/lumina-mgpt/lumina_mgpt:/opt/tianyi/lumina-mgpt/lumina_mgpt/generate_examples:/opt/tianyi/lumina-mgpt/deps:/opt/tianyi/flux2:/workspace)
        fi
        shift
        ;;
    --lumina-video)
        if [[ ! ${MLU_CARDS:-0,1} =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] ||
            [[ ${BASH_REMATCH[1]} -ge ${BASH_REMATCH[2]} ]]; then
            echo "MLU_CARDS must contain two card indices in ascending order" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        for ordinal in "${BASH_REMATCH[@]:1}"; do
            devices+=(--device "/dev/cambricon_dev$ordinal" --device "/dev/cambricon_ipcm$ordinal")
        done
        runtime=(-e MLU_VISIBLE_DEVICES=0,1 -e CUDA_VISIBLE_DEVICES=
            -e PYTHONPATH=/opt/tianyi/lumina-video:/opt/tianyi/lumina-video/deps:/opt/tianyi/imgedit:/opt/tianyi/flux2:/workspace
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
        shift
        ;;
    --sd35-small|--aura-flow036|--pixart-sigma-900m)
        deps=/opt/tianyi/aura-flow036:/opt/tianyi/imgedit:/workspace
        if [ "$1" = --sd35-small ]; then
            deps=/opt/tianyi/sd35-small:$deps
        elif [ "$1" = --pixart-sigma-900m ]; then
            deps=/opt/tianyi/allegro-caption:$deps
        fi
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH="$deps")
        shift
        ;;
    --drawatoon)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e ENABLE_FALLBACK_TO_CPU=0
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/drawatoon:/opt/tianyi/diffusers039-text:/workspace)
        shift
        ;;
    --hummingbird)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e PYTHONPATH=/opt/tianyi/hummingbird/t2v/acceleration/t2v-turbo:/opt/tianyi/hummingbird/t2v:/opt/tianyi/hummingbird/deps:/opt/tianyi/pid/deps:/opt/tianyi/comfy-ltx-control:/workspace)
        shift
        ;;
    --t2v-turbo-ms)
        runtime=(--entrypoint /bin/bash --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false
            -e T2V_TURBO_SOURCE=/opt/tianyi/t2v-turbo-vc2
            -e PYTHONPATH=/opt/tianyi/video-encoder:/opt/tianyi/imgedit:/opt/tianyi/hunyuan3d2/deps:/workspace)
        shift
        set -- /workspace/scripts/t2v_turbo_source.sh ms /usr/local/bin/tianyi-mlu-python "$@"
        ;;
    --t2v-turbo-vc2)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e T2V_TURBO_SOURCE=/opt/tianyi/t2v-turbo-vc2
            -e PYTHONPATH=/opt/tianyi/t2v-turbo-vc2:/opt/tianyi/t2v-turbo-vc2/deps:/opt/tianyi/hunyuan3d2/deps:/opt/tianyi/kiwi-edit:/opt/tianyi/comfy-ltx-av17:/workspace)
        shift
        ;;
    --shotstream)
        runtime=(--device "/dev/cambricon_ipcm$card"
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e PYTHONPATH=/opt/tianyi/shotstream:/opt/tianyi/shotstream/deps:/opt/tianyi/comfy-ltx-av17:/workspace)
        shift
        ;;
    --hidream-i1-dev|--gpt-image-edit|--storymem)
        IFS=, read -r -a cards <<< "${MLU_CARDS:-0,1,2}"
        message="MLU_CARDS must contain three card indices in ascending order"
        if [[ "${#cards[@]}" -ne 3 ]]; then
            echo "$message" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl)
        previous=-1
        for i in "${!cards[@]}"; do
            ordinal=${cards[i]}
            if [[ ! "$ordinal" =~ ^(0|[1-9][0-9]*)$ || "$ordinal" -le "$previous" ]]; then
                echo "$message" >&2
                exit 2
            fi
            if [[ $1 = --gpt-image-edit || $1 = --storymem ]]; then
                devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$i"
                    --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$i")
            else
                devices+=(--device "/dev/cambricon_dev$ordinal" --device "/dev/cambricon_ipcm$ordinal")
            fi
            previous=$ordinal
        done
        if [[ $1 = --storymem ]]; then
            devices+=(--device /dev/cambricon_gdr)
            runtime=(--entrypoint /torch/venv3/pytorch/bin/python
                -e MLU_VISIBLE_DEVICES=0,1,2 -e CUDA_VISIBLE_DEVICES= -e TOKENIZERS_PARALLELISM=false
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                -e PYTHONPATH=/opt/tianyi/storymem:/opt/tianyi/storymem/deps:/opt/tianyi/video-encoder:/workspace)
        elif [[ $1 = --gpt-image-edit ]]; then
            devices+=(--device /dev/cambricon_gdr)
            runtime=(-e MLU_VISIBLE_DEVICES=0,1,2 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                --tmpfs /triton-cache:rw,exec,nosuid,nodev,mode=0700,size=2g -e TRITON_CACHE_DIR=/triton-cache
                -e PYTHONPATH=/opt/tianyi/univa:/opt/tianyi/imgedit:/workspace)
        else
            runtime=(-e MLU_VISIBLE_DEVICES=0,1,2 -e CN_VISIBLE_DEVICES=0,1,2
                -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
                -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8
                -e PYTHONPATH=/opt/tianyi/hunyuan3d2/deps:/workspace)
        fi
        shift
        ;;
    --stepvideo-t2v|--stepvideo-ti2v|--joyai-edit-native|--scail-preview|--lingbot-world|--lingbot-world-v2|--lingbot-world-v2-diffusers)
        visible=0,1,2,3
        if [ "$1" = --lingbot-world ]; then
            visible=0,1,2,3,4,5,6,7
        elif [[ "$1" = --lingbot-world-v2 || "$1" = --scail-preview ]]; then
            visible=0,1,2,3,4
        fi
        IFS=, read -r -a logical <<< "$visible"
        IFS=, read -r -a cards <<< "${MLU_CARDS:-$visible}"
        if [[ "${#cards[@]}" -ne "${#logical[@]}" ]]; then
            echo "MLU_CARDS must contain ${#logical[@]} card indices in ascending order" >&2
            exit 2
        fi
        devices=(--device /dev/cambricon_ctl --device /dev/cambricon_gdr)
        previous=-1
        for index in "${!cards[@]}"; do
            ordinal=${cards[$index]}
            if [[ ! "$ordinal" =~ ^(0|[1-9][0-9]*)$ || "$ordinal" -le "$previous" ]]; then
                echo "MLU_CARDS must contain ${#logical[@]} card indices in ascending order" >&2
                exit 2
            fi
            devices+=(--device "/dev/cambricon_dev$ordinal:/dev/cambricon_dev$index"
                --device "/dev/cambricon_ipcm$ordinal:/dev/cambricon_ipcm$index")
            previous=$ordinal
        done
        runtime=(-e MLU_VISIBLE_DEVICES="$visible" -e CUDA_VISIBLE_DEVICES=
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8)
        if [ "$1" = --joyai-edit-native ]; then
            runtime+=(-e FAST=0 -e OMP_NUM_THREADS=1
                -e PYTHONPATH=/opt/tianyi/joyai-image:/opt/tianyi/joyai-image/src:/opt/tianyi/diffusers-036:/opt/tianyi/joyai-image-edit:/workspace)
        elif [ "$1" = --lingbot-world ]; then
            runtime+=(--entrypoint /torch/venv3/pytorch_infer/bin/python
                -e OMP_NUM_THREADS=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/lingbot-world:/opt/tianyi/scail2-sat/deps:/workspace)
        elif [ "$1" = --scail-preview ]; then
            runtime+=(-e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e SCAIL_LOW_MEMORY_CHECKPOINT_LOAD=1
                -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/scail-preview:/opt/tianyi/scail-preview/deps:/opt/tianyi/video-encoder:/workspace)
        elif [ "$1" = --lingbot-world-v2-diffusers ]; then
            runtime+=(-e MKL_NUM_THREADS=8 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/lingbot-world-v2/diffusers-fp32:/opt/tianyi/lingbot-world-v2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        elif [ "$1" = --stepvideo-ti2v ]; then
            runtime+=(-e MKL_NUM_THREADS=8 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
                -e PYTHONPATH=/opt/tianyi/stepvideo-ti2v:/opt/tianyi/stepvideo-t2v/deps:/opt/tianyi/diffusers039-text:/opt/tianyi/fastvideo/deps:/workspace)
        elif [ "$1" = --lingbot-world-v2 ]; then
            runtime+=(-e MKL_NUM_THREADS=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e PYTHONPATH=/opt/tianyi/lingbot-world-v2:/opt/tianyi/hunyuan3d2/deps:/workspace)
        else
            runtime+=(-e MKL_NUM_THREADS=8
                -e PYTHONPATH=/opt/tianyi/stepvideo-t2v:/opt/tianyi/stepvideo-t2v/deps:/opt/tianyi/diffusers039-text:/opt/tianyi/fastvideo/deps:/workspace)
        fi
        shift
        ;;
    --lingbot-world-nf4)
        runtime=(--entrypoint /torch/venv3/pytorch_infer/bin/python
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e PYTHONPATH=/opt/tianyi/lingbot-nf4:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --mobilewan)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-imgedit
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/mobilewan/scripts:/opt/tianyi/mobilewan:/opt/tianyi/video-encoder:/workspace)
        shift
        ;;
    --contentv)
        runtime=(--device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0" --device /dev/cambricon_gdr
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
            -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 -e TOKENIZERS_PARALLELISM=false
            -e PYTHONPATH=/opt/tianyi/contentv:/opt/tianyi/comfy-ltx098/deps:/workspace)
        shift
        ;;
    --video-as-prompt-wan)
        runtime=(--shm-size 16g --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            --device /dev/cambricon_gdr -e MLU_VISIBLE_DEVICES=0
            -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e OPENBLAS_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/video-as-prompt/wan:/opt/tianyi/comfy-ltx098/deps:/workspace)
        shift
        ;;
    --video-as-prompt)
        runtime=(--shm-size 16g --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e TORCH_ALLOW_TF32_CNNL_OVERRIDE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
            -e PYTHONPATH=/opt/tianyi/video-as-prompt/diffusers/src:/opt/tianyi/comfy-ltx098/deps:/workspace)
        shift
        ;;
    --candle-ltx)
        site=/torch/venv3/pytorch/lib/python3.12/site-packages
        runtime=(--entrypoint /torch/venv3/pytorch/bin/python --device /dev/cambricon_gdr
            --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1
            -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0
            -e LD_LIBRARY_PATH="$site/torch/lib:$site/torch_mlu/csrc/lib:$site/torch_mlu_ops/lib:/usr/local/neuware/lib64")
        shift
        ;;
    --candle-ltx-score)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench --device "/dev/cambricon_ipcm$card:/dev/cambricon_ipcm0"
            -e TIANYI_VBENCH_T2V=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e MLU_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
        shift
        ;;
    --vbench-t2v-native-amt)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench --device "/dev/cambricon_ipcm$card"
            -e "TIANYI_VBENCH_AMT_MEMORY_MIB=${TIANYI_VBENCH_AMT_MEMORY_MIB:-40441.35}" -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0 -e OMP_NUM_THREADS=8)
        shift
        ;;
    --vbench-t2v|--vbench-t2v-two-threads|--vbench-t2v-four-threads|--vbench-t2v-eight-threads|--vbench-t2v-clip|--vbench-t2v-native-warp|--vbench-t2v-single-thread|--vbench-t2v-no-fallback|--vbench-i2v-gather)
        tf32=0
        threads=8
        if [[ "$1" == --vbench-t2v-single-thread || "$1" == --vbench-t2v-no-fallback ]]; then
            threads=1
        elif [ "$1" = --vbench-t2v-two-threads ]; then
            threads=2
        elif [ "$1" = --vbench-t2v-four-threads ]; then
            threads=4
        fi
        if [ "$1" = --vbench-t2v-clip ]; then
            tf32=1
        fi
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench --device "/dev/cambricon_ipcm$card"
            -e TIANYI_VBENCH_T2V=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE="$tf32" -e OMP_NUM_THREADS="$threads")
        if [ "$1" = --vbench-t2v-two-threads ]; then
            runtime+=(-e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2)
        elif [ "$1" = --vbench-t2v-four-threads ]; then
            runtime+=(-e MKL_NUM_THREADS=4)
        elif [ "$1" = --vbench-t2v-eight-threads ]; then
            runtime+=(-e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        if [ "$1" = --vbench-t2v-no-fallback ]; then
            runtime+=(-e MLU_VISIBLE_DEVICES=0 -e MKL_NUM_THREADS=1 -e TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT=0
                -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0)
        fi
        # This I2V run uses the same CPU AMT warp as T2V. CoTracker stays on MLU.
        if [ "$1" = --vbench-i2v-gather ]; then
            runtime+=(-e TIANYI_VBENCH_GATHER=1 -e MKL_NUM_THREADS=8
                -e OPENBLAS_NUM_THREADS=8 -e OPENCV_FOR_THREADS_NUM=8)
        fi
        if [ "$1" = --vbench-t2v-native-warp ]; then
            runtime+=(-e TIANYI_VBENCH_AMT_ALIGN_CORNERS=1 -e MKL_NUM_THREADS=8)
        fi
        shift
        ;;
    --vbench-i2v-cpu-border|--vbench-i2v-native-warp|--vbench-i2v-clip|--vbench-i2v-gather-5d|--vbench-i2v-legacy-resize|--vbench-i2v-disable-custom-tf32|--vbench-i2v-split-time)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench --device "/dev/cambricon_ipcm$card"
            -e TIANYI_VBENCH_AMT_MEMORY_MIB
            -e TIANYI_VBENCH_DISABLE_CUSTOM_TF32=1 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
        if [ "$1" = --vbench-i2v-gather-5d ]; then
            runtime+=(-e TIANYI_VBENCH_GATHER_5D=1 -e TIANYI_VBENCH_CLAMP_4D)
        fi
        if [ "$1" = --vbench-i2v-cpu-border ]; then
            runtime+=(-e TIANYI_VBENCH_CPU_BORDER=1 -e TIANYI_VBENCH_LEGACY_RESIZE)
        elif [ "$1" = --vbench-i2v-native-warp ]; then
            runtime+=(-e TIANYI_VBENCH_AMT_ALIGN_CORNERS=1)
        elif [ "$1" = --vbench-i2v-clip ]; then
            runtime+=(-e TIANYI_VBENCH_I2V_CLIP=1 -e TIANYI_VBENCH_LEGACY_RESIZE=1)
        elif [ "$1" = --vbench-i2v-legacy-resize ]; then
            runtime+=(-e TIANYI_VBENCH_LEGACY_RESIZE=1)
        elif [ "$1" = --vbench-i2v-split-time ]; then
            runtime+=(-e TIANYI_VBENCH_SPLIT_TIME=1)
        fi
        shift
        ;;
    --vbench-cpu|--vbench-i2v-cpu|--vbench-cpu-legacy-resize)
        devices=()
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-vbench -e TIANYI_VBENCH_CPU=1
            -e TIANYI_VBENCH_AMT_MEMORY_MIB -e TIANYI_VBENCH_MIXED_CLIP)
        if [ "$1" = --vbench-cpu-legacy-resize ]; then
            runtime+=(-e TIANYI_VBENCH_LEGACY_RESIZE=1)
        fi
        shift
        ;;
    --qwen-edit-causal)
        runtime=(--entrypoint /usr/local/bin/tianyi-mlu-wan-vace --device "/dev/cambricon_ipcm$card"
            -e PYTHONPATH=/opt/tianyi/qwen-edit-causal:/workspace
            -e MLU_VISIBLE_DEVICES=0 -e TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE=0)
        shift
        ;;
    --flux2|--flux2-kv|--wan-vace|--vbench|--ltx|--comfy-ltx|--comfy-gguf)
        runtime=(--entrypoint "/usr/local/bin/tianyi-mlu-${1#--}" --device "/dev/cambricon_ipcm$card")
        shift
        ;;
esac

if [[ -n "$network" && " ${runtime[*]} " != *" --network "* ]]; then
    runtime+=(--network "$network")
fi

mkdir -p "$outputs" "$cache"
exec docker run --rm --ipc host \
    "${devices[@]}" \
    -v "$root:$workspace:ro" -v "$outputs:/outputs" -v "$cache:/hf-cache" \
    -e HF_HOME=/hf-cache -e TORCH_HOME=/hf-cache/torch \
    -e HF_TOKEN -e HF_ENDPOINT -e HF_HUB_OFFLINE -e GENEVAL_CLIP_WEIGHTS \
    "${runtime[@]}" -w "$workspace" "$image" "$@"
