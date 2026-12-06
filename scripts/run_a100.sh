#!/usr/bin/env bash
set -eu

profile=$1
shift
build_only=false
if [[ "${1:-}" == --build-only ]]; then
    build_only=true
fi
root=$(cd "$(dirname "$0")/.." && pwd)
runtime_env=()
use_gpu=true
required_label=
required_value=
system_path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
case "$profile" in
    a100-cu124) runtime_env=(-e PATH="/usr/local/cuda-12.4/bin:$system_path") ;;
    a100-cu124-conflux|a100-cu124-conflux-score)
        if [[ "$profile" == *-score ]]; then
            use_gpu=false
        fi
        profile=a100-cu124
        required_label=io.github.aca-lab.tianyi.conflux
        required_value=1
        runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/conflux -e OMP_NUM_THREADS=8
                     -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-anyline)
        profile=a100-cu124
        use_gpu=false
        required_label=io.github.aca-lab.tianyi.anyline
        required_value=1
        runtime_env=(-e PYTHONPATH=/opt/tianyi/anyline/src)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-dexined)
        profile=a100-cu124
        required_label=io.github.aca-lab.tianyi.dexined
        required_value=1
        runtime_env=(-e PATH="/usr/local/cuda-12.4/bin:$system_path" -e PYTHONPATH=/opt/tianyi)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-clear)
        profile=a100-cu124
        required_label=io.github.aca-lab.tianyi.clear-cogvideox
        required_value=1
        runtime_env=(-e PATH="/usr/local/cuda-12.4/bin:$system_path" -e PYTHONPATH=/opt/tianyi/clear-cogvideox:/opt/tianyi/bnb0455)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-sparsectrl)
        profile=a100-cu124
        cuda_libs=/usr/local/lib/python3.8/dist-packages/nvidia
        libs=/usr/local/lib
        for lib in cublas cuda_runtime cuda_cupti cuda_nvrtc cudnn cufft curand cusolver cusparse nccl nvjitlink nvtx; do
            libs=$libs:$cuda_libs/$lib/lib
        done
        runtime_env=(-e PATH="/usr/local/cuda-12.4/bin:$system_path" -e LD_LIBRARY_PATH="$libs" -e BNB_CUDA_VERSION=123 -e OMP_NUM_THREADS=1)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-seg-room)
        profile=a100-cu124
        required_label=io.github.aca-lab.tianyi.seg-room
        required_value=1
        runtime_env=(-e PYTHONPATH=/opt/tianyi/seg-room:/opt/tianyi/seg-room/deps)
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        ;;
    a100-cu124-loger)
        profile=a100-cu124
        runtime_env=(-e PATH="/usr/local/cuda-12.4/bin:$system_path")
        case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
        set -- bash /workspace/tianyi/models/loger/author_source.sh "$@"
        ;;
    a100-cu117-mofa-hybrid|a100-cu117-mofa-hybrid-prep)
        if [[ "$profile" == *-prep ]]; then
            use_gpu=false
        fi
        profile=a100-cu117
        required_label=io.github.aca-lab.tianyi.mofa-hybrid
        required_value=1
        mofa=/opt/tianyi/mofa-hybrid
        runtime_env=(-e PATH="/opt/tianyi/xdance/bin:/opt/vbench/bin:$system_path"
                     -e PYTHONPATH="/workspace:$mofa:$mofa/sadtalker_video2pose:$mofa/deps"
                     -e CUDA_HOME=/usr/local/cuda-11.7 -e CUDA_PATH=/usr/local/cuda-11.7
                     -e LD_LIBRARY_PATH="/usr/local/cuda-11.7/lib64:/usr/local/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib")
        ;;
    a100-cu117-openpose)
        profile=a100-cu117
        required_label=io.github.aca-lab.tianyi.annotators-openpose
        required_value=1
        runtime_env=(-e PYTHONPATH=/opt/tianyi/annotators-openpose)
        ;;
    a100-cu117-eval) profile=a100-cu117 ;;
    a100-cu117-eval-cpu)
        profile=a100-cu117
        use_gpu=false
        ;;
    a100-cu117-handpose-eval)
        profile=a100-cu117
        use_gpu=false
        required_label=io.github.aca-lab.tianyi.handpose-eval
        required_value=1
        runtime_env=(-e PATH="/opt/tianyi/handpose/bin:$system_path")
        ;;
    a100-cu117-watermark|a100-cu117-watermark-eval)
        if [[ "$profile" == a100-cu117-watermark-eval ]]; then
            GPU_ID=${GPU_ID:-0,1,2,3}
        fi
        profile=a100-cu117
        required_label=io.github.aca-lab.tianyi.watermark-anything
        required_value=1
        runtime_env=(-e PATH="/opt/vbench/bin:$system_path" -e PYTHONPATH=/opt/tianyi/wam
                     -e PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128)
        ;;
    a100-cu117-matrix-game-idm)
        profile=a100-cu117
        required_label=io.github.aca-lab.tianyi.matrix-game-idm
        required_value=1
        runtime_env=(-e PATH="/opt/vbench/bin:$system_path"
                     -e PYTHONPATH=/opt/tianyi/matrix-game-idm:/opt/tianyi/matrix-game-idm/deps:/opt/tianyi/matrix-game-idm/GameWorld/third_party/IDM)
        ;;
    a100-cu117-vbench|a100-cu117-vbench-cpu|a100-cu117-vbench-custom100|a100-cu117-xdance)
        if [ "$profile" = a100-cu117-xdance ]; then
            required_label=io.github.aca-lab.tianyi.xdance-ffmpeg
            required_value=4.4.2
        fi
        eval_profile=$profile
        profile=a100-cu117
        if [ "$eval_profile" = a100-cu117-vbench-cpu ]; then
            use_gpu=false
        fi
        runtime_env=(-e PATH="/opt/vbench/bin:$system_path" -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                     -e OPENBLAS_NUM_THREADS=8 -e OPENCV_FOR_THREADS_NUM=8)
        if [ "$eval_profile" = a100-cu117-vbench-custom100 ]; then
            required_label=io.github.aca-lab.tianyi.vbench-custom100
            required_value=2
            runtime_env+=(-e PYTHONPATH=/opt/tianyi/vbench-custom100)
        fi
        ;;
    a100-cu124-*)
        required_label=io.github.aca-lab.tianyi.python310
        required_value=3.10.21
        bin=/opt/python310/bin
        case "$profile" in
            a100-cu124-tryoffanyone)
                required_label=io.github.aca-lab.tianyi.tryoffanyone
                required_value=1
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/tryoffanyone:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-py310) ;;
            a100-cu124-conflux-prep)
                use_gpu=false
                required_label=io.github.aca-lab.tianyi.conflux
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/conflux/prep:/opt/tianyi/numpy226
                             -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1)
                ;;
            a100-cu124-craftsman)
                required_label=io.github.aca-lab.tianyi.craftsman
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
                             -e PYTHONPATH="/workspace:/opt/tianyi/craftsman:/opt/tianyi/craftsman/deps:/opt/tianyi/midi-3d/deps:/opt/tianyi/wavedit/deps")
                ;;
            a100-cu124-shaper|a100-cu124-shaper-cpu)
                if [[ "$profile" == *-cpu ]]; then use_gpu=false; fi
                required_label=io.github.aca-lab.tianyi.shaper
                required_value=1
                runtime_env=(-e PYTHONPATH="/workspace:/opt/tianyi/shaper/deps:/opt/tianyi/midi-3d/deps"
                             -e CC=gcc-10 -e CXX=g++-10)
                ;;
            a100-cu124-merlin)
                required_label=io.github.aca-lab.tianyi.merlin
                required_value=1
                runtime_env=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                             -e PYTHONPATH="/workspace:/opt/tianyi/merlin:/opt/tianyi/merlin/deps:/opt/tianyi/nv-generate/deps")
                ;;
            a100-cu124-en3d-animation)
                use_gpu=false
                required_label=io.github.aca-lab.tianyi.en3d-animation
                required_value=1
                bin="/opt/3dtopia-env/bin:/opt/blender-3.1.2:$bin"
                runtime_env=(-e PYTHONPATH="/workspace:/opt/tianyi/en3d/lib/animation")
                ;;
            a100-cu124-thinksound)
                required_label=io.github.aca-lab.tianyi.thinksound
                required_value=1
                thinksound=/opt/tianyi/thinksound
                runtime_env=(--shm-size=8g -e PYTHONPATH="/workspace:$thinksound:$thinksound/deps:/opt/tianyi/pandas:/opt/tianyi/mova/deps:/opt/tianyi/meigen-multitalk/deps")
                ;;
            a100-cu124-sculpt4d|a100-cu124-sculpt4d-cpu)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                required_label=io.github.aca-lab.tianyi.sculpt4d
                required_value=1
                sculpt4d=/opt/tianyi/sculpt4d
                runtime_env=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e TOKENIZERS_PARALLELISM=false
                             -e PYTHONPATH="/workspace:$sculpt4d:$sculpt4d/deps")
                ;;
            a100-cu124-magihuman-fp8)
                required_label=io.github.aca-lab.tianyi.magihuman-fp8
                required_value=1
                magi=/opt/tianyi/magihuman-fp8
                runtime_env=(--shm-size=16g -e CPU_OFFLOAD=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e PYTHONPATH="/workspace:$magi:$magi/deps:/opt/tianyi/psi-05-deps:/opt/tianyi/livetalk-deps:/opt/tianyi/flash-attn")
                ;;
            a100-cu124-longvie2)
                required_label=io.github.aca-lab.tianyi.longvie2
                required_value=1
                longvie=/opt/tianyi/longvie2
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
                             -e PYTHONPATH="/workspace:$longvie:$longvie/utils:/opt/tianyi/yume-deps:/opt/tianyi/parquet19:/opt/tianyi/pandas:$longvie/deps:/opt/tianyi/flash-attn")
                ;;
            a100-cu124-gamecraft)
                required_label=io.github.aca-lab.tianyi.gamecraft
                required_value=1
                gamecraft=/opt/tianyi/gamecraft
                runtime_env=(--shm-size=16g -e DISABLE_SP=1 -e CPU_OFFLOAD=1 -e NUM_GPU=1
                             -e PYTHONPATH="/workspace:$gamecraft:$gamecraft/deps:/opt/tianyi/flash-attn:/opt/tianyi/pandas")
                ;;
            a100-cu124-wbench-navigation)
                required_label=io.github.aca-lab.tianyi.wbench-navigation
                required_value=1
                wbench=/opt/tianyi/wbench
                runtime_env=(--shm-size=8g -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                             -e PYTHONPATH="/workspace:$wbench:$wbench/deps:/opt/megasam-base:/opt/megasam-base/droid_slam:/opt/megasam-base/thirdparty/lietorch:/opt/tianyi/xformers-029p2")
                ;;
            a100-cu124-one2345)
                required_label=io.github.aca-lab.tianyi.one2345
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                one2345=/opt/tianyi/one2345
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=4
                             -e U2NET_HOME=/root/.cache/torch/one2345
                             -e PYTHONPATH="/workspace:$one2345:$one2345/deps:/opt/tianyi/zero123:/opt/tianyi/u2net:/opt/tianyi/lightning19")
                ;;
            a100-cu124-cubecomposer)
                required_label=io.github.aca-lab.tianyi.cubecomposer
                required_value=1
                cubecomposer=/opt/tianyi/cubecomposer
                runtime_env=(-e PYTHONPATH="/workspace:$cubecomposer:$cubecomposer/deps:/opt/tianyi/modelscope142:/opt/tianyi/pandas"
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-make-it-animatable)
                required_label=io.github.aca-lab.tianyi.make-it-animatable
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                mia=/opt/tianyi/make-it-animatable
                runtime_env=(-e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
                             -e PYTHONPATH="/workspace:$mia:$mia/puppeteer:/opt/tianyi/midi-3d/deps")
                ;;
            a100-cu124-asset-harvester)
                required_label=io.github.aca-lab.tianyi.asset-harvester
                required_value=1
                asset_harvester=/opt/tianyi/asset-harvester
                runtime_env=(--shm-size=12g -e OMP_NUM_THREADS=8
                             -e PYTHONPATH="/workspace:$asset_harvester:$asset_harvester/deps:/opt/tianyi/xformers-029p2")
                ;;
            a100-cu124-animegamer)
                required_label=io.github.aca-lab.tianyi.animegamer
                required_value=1
                animegamer=/opt/tianyi/animegamer
                runtime_env=(--shm-size=16g -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e PYTHONPATH="/workspace:$animegamer:$animegamer/deps:/opt/tianyi/qwen2vl-flux/deps:/opt/tianyi/mtvcraft/deps:/opt/tianyi/xformers-029p2")
                ;;
            a100-cu124-stdgen|a100-cu124-stdgen-cpu)
                required_label=io.github.aca-lab.tianyi.stdgen
                required_value=1
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                    runtime_env=(-e PYTHONPATH=/opt/tianyi/stdgen/deps -e LIBGL_ALWAYS_SOFTWARE=1)
                else
                    bin="/opt/3dtopia-env/bin:$bin"
                    stdgen=/opt/tianyi/stdgen
                    runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                                 -e PYTHONPATH="$stdgen:$stdgen/deps:/opt/tianyi/xformers-029p2:/opt/tianyi/vidxtend/deps:/opt/tianyi/skyreels-a1/deps:/opt/tianyi/tooncomposer/deps")
                fi
                ;;
            a100-cu124-easyvolcap|a100-cu124-easyvolcap-cpu)
                required_label=io.github.aca-lab.tianyi.easyvolcap
                required_value=1
                easyvolcap=/opt/tianyi/easyvolcap
                runtime_env=(--shm-size=16g -e PYTHONPATH="$easyvolcap:$easyvolcap/deps:/opt/tianyi/vggsfm/deps:/opt/tianyi/mova/deps:/opt/tianyi/dora-render")
                if [[ "$profile" == *-cpu ]]; then use_gpu=false; fi
                ;;
            a100-cu124-sat3dgen|a100-cu124-sat3dgen-cpu)
                required_label=io.github.aca-lab.tianyi.sat3dgen
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sat3dgen:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/dora-render:/opt/tianyi/tooncomposer/deps)
                if [[ "$profile" == *-cpu ]]; then use_gpu=false; fi
                ;;
            a100-cu124-isotropic3d|a100-cu124-isotropic3d-data)
                required_label=io.github.aca-lab.tianyi.isotropic3d
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                isotropic=/opt/tianyi/isotropic3d
                runtime_env=(--shm-size=16g -e CUDA_VISIBLE_DEVICES=0
                             -e PYTHONPATH="$isotropic:$isotropic/isotropic:$isotropic/deps:/opt/tianyi/mvsplat/deps:/opt/tianyi/pixelsplat/env/lib/python3.10/site-packages:/opt/tianyi/mova/deps")
                if [[ "$profile" == *-data ]]; then use_gpu=false; fi
                ;;
            a100-cu124-cubepart|a100-cu124-cubepart-cpu)
                required_label=io.github.aca-lab.tianyi.cubepart
                required_value=1
                cubepart=/opt/tianyi/cubepart
                runtime_env=(--shm-size=12g -e TORCHDYNAMO_DISABLE=1 -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e PYTHONPATH="$cubepart:$cubepart/deps:/opt/tianyi/hunyuan-video15/deps")
                if [[ "$profile" == *-cpu ]]; then use_gpu=false; fi
                ;;
            a100-cu124-jit-b-fd-sim)
                required_label=io.github.aca-lab.tianyi.fd-loss
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fd-loss -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1)
                ;;
            a100-cu124-instantir)
                required_label=io.github.aca-lab.tianyi.instantir
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/instantir:/opt/tianyi/instantir/deps)
                ;;
            a100-cu124-openvid-stdit)
                required_label=io.github.aca-lab.tianyi.kairos
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kairos/deps:/opt/tianyi/pixart-caption:/opt/tianyi/xformers-029p2)
                set -- bash /workspace/tianyi/models/openvid_stdit/author_source.sh "$@"
                ;;
            a100-cu124-storymem)
                required_label=io.github.aca-lab.tianyi.storymem
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/storymem:/opt/tianyi/storymem/deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-cointeract)
                required_label=io.github.aca-lab.tianyi.cointeract
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cointeract/source:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages)
                ;;
            a100-cu124-leffa)
                required_label=io.github.aca-lab.tianyi.leffa
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/leffa/source:/opt/tianyi/leffa/deps:/opt/tianyi/leffa/densepose -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-imagdressing)
                required_label=io.github.aca-lab.tianyi.imagdressing
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/imagdressing/deps)
                ;;
            a100-cu124-idm-vton)
                required_label=io.github.aca-lab.tianyi.idm-vton
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/idm-vton:/opt/tianyi/instantir/deps)
                ;;
            a100-cu124-py310-cpu) use_gpu=false ;;
            a100-cu124-skeleton-transfer)
                use_gpu=false
                required_label=io.github.aca-lab.tianyi.skeleton-transfer
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/anyline/src:/opt/tianyi/davis-pose/deps -e AUX_ORT_PROVIDERS=CPUExecutionProvider -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-fivebench)
                required_label=io.github.aca-lab.tianyi.fivebench
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fivebench)
                ;;
            a100-cu124-py310-ffmpeg44|a100-cu124-py310-ffmpeg44-cpu)
                required_label=io.github.aca-lab.tianyi.gguf-ffmpeg44
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-ati)
                required_label=io.github.aca-lab.tianyi.ati
                required_value=1
                runtime_env=(--shm-size=32g
                             -e PYTHONPATH=/opt/tianyi/ati:/opt/tianyi/transformers457:/opt/tianyi/skyreels-parallel:/opt/tianyi/flash-attn
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-humo)
                required_label=io.github.aca-lab.tianyi.humo
                required_value=1
                bin="/opt/tianyi/humo/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/humo:/opt/tianyi/humo/humo:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-mova)
                required_label=io.github.aca-lab.tianyi.mova
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mova:/opt/tianyi/mova/deps:/opt/tianyi/transformers457:/opt/tianyi/kairos/deps:/opt/tianyi/nava/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages)
                ;;
            a100-cu124-stable-animator)
                required_label=io.github.aca-lab.tianyi.stable-animator
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stable-animator:/opt/tianyi/stable-animator/deps:/opt/tianyi/diffusers038:/opt/tianyi/transformers457:/opt/tianyi/wan22-torch25:/opt/tianyi/ort1202:/opt/tianyi/facexlib:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-stable-avatar)
                required_label=io.github.aca-lab.tianyi.stable-avatar
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stable-avatar:/opt/tianyi/stable-avatar/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-joyvasa)
                required_label=io.github.aca-lab.tianyi.joyvasa
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/joyvasa:/opt/tianyi/xpose:/opt/tianyi/ort1202:/opt/tianyi/liveportrait/deps:/opt/tianyi/kairos/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
                             -e IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg)
                ;;
            a100-cu124-livetalk)
                required_label=io.github.aca-lab.tianyi.livetalk
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/livetalk-deps:/opt/tianyi/nava/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/flash-attn
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-vista4d)
                required_label=io.github.aca-lab.tianyi.vista4d
                required_value=1
                vista=/opt/tianyi/vista4d
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$vista:$vista/deps:/opt/tianyi/transformers457:/opt/tianyi/krea2-diffsynth/deps")
                ;;
            a100-cu124-videocof)
                required_label=io.github.aca-lab.tianyi.videocof
                required_value=1
                runtime_env=(-e VIDEOCOF_SOURCE=/opt/tianyi/videocof -e PYTHONPATH=/opt/tianyi/openai-clip
                             -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-flashhead)
                required_label=io.github.aca-lab.tianyi.flashhead
                required_value=1
                flashhead=/opt/tianyi/flashhead
                runtime_env=(--shm-size=8g -e FLASHHEAD_SOURCE="$flashhead"
                             -e PYTHONPATH="$flashhead:$flashhead/deps:/opt/tianyi/mediapipe-face:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/flash-attn"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-flashtalk)
                required_label=io.github.aca-lab.tianyi.flashtalk
                required_value=1
                flashtalk=/opt/tianyi/flashtalk
                runtime_env=(--shm-size=16g -e FLASHTALK_SOURCE="$flashtalk"
                             -e PYTHONPATH="$flashtalk:$flashtalk/deps:/opt/tianyi/livetalk-deps:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/flash-attn"
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-omniavatar)
                required_label=io.github.aca-lab.tianyi.omniavatar
                required_value=1
                omniavatar=/opt/tianyi/omniavatar
                runtime_env=(-e OMNIAVATAR_SOURCE="$omniavatar"
                             -e PYTHONPATH="/workspace:$omniavatar:/opt/tianyi/livetalk-deps:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/flash-attn"
                             -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-live-avatar)
                required_label=io.github.aca-lab.tianyi.live-avatar
                required_value=1
                avatar=/opt/tianyi/live-avatar
                runtime_env=(--shm-size=32g -e PYTHONPATH="$avatar:$avatar/deps:/opt/tianyi/nava/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/yume-deps:/opt/tianyi/flash-attn"
                             -e NCCL_CUMEM_ENABLE=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e LIVEAVATAR_DIT_FSDP_RANKS=4 -e LIVEAVATAR_DEFER_LORA_FSDP=1 -e ENABLE_COMPILE=false
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-chronomagic-chscore)
                required_label=io.github.aca-lab.tianyi.chronomagic-chscore
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/chronomagic/CHScore)
                ;;
            a100-cu124-t3-video)
                required_label=io.github.aca-lab.tianyi.t3-video
                required_value=1
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH=/opt/tianyi/t3-video:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/skyreels-deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-flashportrait)
                required_label=io.github.aca-lab.tianyi.flashportrait
                required_value=1
                portrait=/opt/tianyi/flashportrait
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$portrait:$portrait/deps:/opt/tianyi/diffusers038:/opt/tianyi/transformers457:/opt/tianyi/ort1202:/opt/tianyi/void/deps:/opt/tianyi/skyreels-deps:/opt/tianyi/skyreels-parallel:/opt/tianyi/ic-custom/deps")
                ;;
            a100-cu124-mocha)
                required_label=io.github.aca-lab.tianyi.mocha
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mocha:/opt/tianyi/mocha/deps:/opt/tianyi/wan22-torch25)
                ;;
            a100-cu124-mochabench-syncnet|a100-cu124-mochabench-syncnet-cpu)
                if [[ "$profile" == a100-cu124-mochabench-syncnet-cpu ]]; then use_gpu=false; fi
                required_label=io.github.aca-lab.tianyi.mochabench-syncnet
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mochabench-syncnet:/opt/tianyi/syncnet-cpu:/opt/tianyi/syncnet/deps:/opt/tianyi/musev/deps)
                ;;
            a100-cu124-joyhallo)
                required_label=io.github.aca-lab.tianyi.joyhallo
                required_value=1
                joyhallo=/opt/tianyi/joyhallo
                runtime_env=(-e PYTHONPATH="$joyhallo:$joyhallo/deps:/opt/tianyi/vidxtend/deps:/opt/tianyi/mediapipe-face:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/ecomid/lib/python3.10/site-packages"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-skyreels-v3-a2v)
                required_label=io.github.aca-lab.tianyi.skyreels-v3-a2v
                required_value=1
                skyreels=/opt/tianyi/skyreels-v3-a2v
                runtime_env=(-e PYTHONPATH="$skyreels:$skyreels/deps:/opt/tianyi/livetalk-deps:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/flash-attn"
                             -e TOKENIZERS_PARALLELISM=false -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-phantom)
                required_label=io.github.aca-lab.tianyi.phantom
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/phantom:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-seine)
                required_label=io.github.aca-lab.tianyi.seine
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/seine:/opt/tianyi/seine/deps)
                ;;
            a100-cu124-alayaworld)
                required_label=io.github.aca-lab.tianyi.alayaworld
                required_value=1
                bin="/opt/tianyi/alayaworld/env/bin:$bin"
                runtime_env=(-e LD_LIBRARY_PATH=/usr/local/lib -e OMP_NUM_THREADS=8
                             -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-lumina-video)
                required_label=io.github.aca-lab.tianyi.lumina-video
                required_value=1
                GPU_ID=${GPU_ID:-0,1}
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lumina-video:/opt/tianyi/lumina-video/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-magictime)
                required_label=io.github.aca-lab.tianyi.magictime
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/magictime:/opt/tianyi/magictime/deps:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/xformers-029p2
                             -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)
                ;;
            a100-cu124-gpt-image-edit)
                required_label=io.github.aca-lab.tianyi.wan22-a14b
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan22-torch25)
                ;;
            a100-cu124-longcat-video)
                required_label=io.github.aca-lab.tianyi.longcat-video
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/longcat-video:/opt/tianyi/longcat-video/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-transpixar)
                required_label=io.github.aca-lab.tianyi.transpixar
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transpixar/CogVideoX)
                ;;
            a100-cu124-raven)
                required_label=io.github.aca-lab.tianyi.raven
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/raven:/opt/tianyi/raven/deps:/opt/tianyi/flash-attn
                             -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)
                ;;
            a100-cu124-t2v-turbo-ms)
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers-4.56)
                set -- bash /workspace/scripts/t2v_turbo_source.sh ms "$@"
                ;;
            a100-cu124-t2v-turbo-vc2)
                required_label=io.github.aca-lab.tianyi.hummingbird
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hummingbird/deps:/opt/tianyi/kolors-inpaint)
                set -- bash /workspace/scripts/t2v_turbo_source.sh vc2 "$@"
                ;;
            a100-cu124-videocrafter2)
                required_label=io.github.aca-lab.tianyi.videocrafter2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/videocrafter2:/opt/tianyi/videocrafter2/scripts/evaluation:/opt/tianyi/videocrafter2/deps:/opt/tianyi/lightning19:/opt/tianyi/yume-deps:/opt/tianyi/kolors-inpaint)
                ;;
            a100-cu124-hummingbird)
                required_label=io.github.aca-lab.tianyi.hummingbird
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hummingbird/t2v/acceleration/t2v-turbo:/opt/tianyi/hummingbird/deps:/opt/tianyi/kolors-inpaint
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-kairos)
                required_label=io.github.aca-lab.tianyi.kairos
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kairos:/opt/tianyi/kairos/deps:/opt/tianyi/transformers457:/opt/tianyi/autoawq:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/lm-eval:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-kairos-dmd)
                required_label=io.github.aca-lab.tianyi.kairos-dmd
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kairos-dmd:/opt/tianyi/kairos/deps:/opt/tianyi/autoawq:/opt/python310/lib/python3.10/site-packages:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/lm-eval:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-abot-world)
                required_label=io.github.aca-lab.tianyi.abot-world
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/abot-world:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-ipadapter-instruct)
                required_label=io.github.aca-lab.tianyi.ipadapter-instruct
                required_value=1
                bin="/opt/tianyi/ipadapter-instruct/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ipadapter-instruct)
                ;;
            a100-cu124-xverse)
                required_label=io.github.aca-lab.tianyi.xverse
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/xverse:/opt/tianyi/xverse/deps)
                ;;
            a100-cu124-omniweaving-i2v)
                required_label=io.github.aca-lab.tianyi.omniweaving-i2v
                required_value=1
                omniweaving=/opt/tianyi/omniweaving
                runtime_env=(--shm-size=16g
                    -e PYTHONPATH="$omniweaving:$omniweaving/i2v-deps:$omniweaving/deps:/opt/tianyi/transformers457:/opt/tianyi/flash-attn"
                    -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=29629 -e RANK=0 -e WORLD_SIZE=1 -e LOCAL_RANK=0)
                ;;
            a100-cu124-omniweaving)
                required_label=io.github.aca-lab.tianyi.omniweaving
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/omniweaving:/opt/tianyi/omniweaving/deps:/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-contentv)
                required_label=io.github.aca-lab.tianyi.contentv
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/contentv)
                ;;
            a100-cu124-dcm)
                required_label=io.github.aca-lab.tianyi.dcm
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dcm:/opt/tianyi/dcm/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-longlive2)
                required_label=io.github.aca-lab.tianyi.longlive2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/longlive2:/opt/tianyi/longlive2/deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-memflow)
                required_label=io.github.aca-lab.tianyi.memflow
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/memflow:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-longlive-rag)
                required_label=io.github.aca-lab.tianyi.longlive-rag
                required_value=1
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH=/opt/tianyi/longlive-rag:/opt/tianyi/longlive-rag/deps:/opt/tianyi/wan22-torch25:/opt/tianyi/longlive2/deps
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-brushedit)
                required_label=io.github.aca-lab.tianyi.brushedit
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/brushedit/src:/opt/tianyi/brushedit
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-lbm)
                required_label=io.github.aca-lab.tianyi.lbm
                required_value=1
                bin=/opt/tianyi/lbm/env/bin
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lbm/src)
                ;;
            a100-cu124-pmrf)
                required_label=io.github.aca-lab.tianyi.pmrf
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pmrf:/opt/tianyi/pmrf/deps:/opt/tianyi/pmrf/wandb
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-diffusionlight)
                required_label=io.github.aca-lab.tianyi.diffusionlight
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusionlight:/opt/tianyi/diffusionlight/deps)
                ;;
            a100-cu124-ic-custom)
                required_label=io.github.aca-lab.tianyi.ic-custom
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ic-custom/src:/opt/tianyi/ic-custom/deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-varedit)
                required_label=io.github.aca-lab.tianyi.varedit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/varedit:/opt/tianyi/varedit/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-mobilewan)
                required_label=io.github.aca-lab.tianyi.mobilewan
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mobilewan/scripts:/opt/tianyi/mobilewan
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-onlyflow)
                required_label=io.github.aca-lab.tianyi.onlyflow
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/onlyflow
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-unianimate|a100-cu124-unianimate-cpu)
                required_label=io.github.aca-lab.tianyi.unianimate
                required_value=1
                unianimate=/opt/tianyi/unianimate
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                    runtime_env=(-e PYTHONPATH="$unianimate:/opt/tianyi/ort1202:/opt/tianyi/tooncomposer/deps"
                                 -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                else
                    runtime_env=(-e PYTHONPATH="$unianimate:/opt/tianyi/lumina-mgpt/deps:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/dfloat11/python:/opt/tianyi/controlnet-aux007:/opt/tianyi/flash-attn"
                                 -e TOKENIZERS_PARALLELISM=false)
                fi
                ;;
            a100-cu124-lynx)
                required_label=io.github.aca-lab.tianyi.lynx
                required_value=1
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH=/opt/tianyi/lynx:/opt/tianyi/lynx/deps:/opt/tianyi/dcm/deps:/opt/tianyi/ort1202:/opt/tianyi/facexlib:/opt/tianyi/flash-attn:/opt/ecomid/lib/python3.10/site-packages:/opt/tensorflow220/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/cuda/lib64
                             -e OPENNSFW2_HOME=/root/.cache/torch/lynx -e USE_TF=0
                             -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e TF_CPP_MIN_LOG_LEVEL=3 -e TOKENIZERS_PARALLELISM=false
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-steadydancer|a100-cu124-steadydancer-cpu)
                required_label=io.github.aca-lab.tianyi.steadydancer
                required_value=1
                steadydancer=/opt/tianyi/steadydancer
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                    runtime_env=(-e STEADYDANCER_SOURCE="$steadydancer"
                                 -e PYTHONPATH="$steadydancer:/opt/tianyi/ort1202:/opt/tianyi/skyreels-deps"
                                 -e OMP_NUM_THREADS=1)
                else
                    runtime_env=(--shm-size=32g
                                 -e PYTHONPATH="$steadydancer:/opt/tianyi/transformers457:/opt/tianyi/skyreels-parallel:/opt/tianyi/flash-attn"
                                 -e TOKENIZERS_PARALLELISM=false)
                fi
                ;;
            a100-cu124-steadydancer-gguf)
                required_label=io.github.aca-lab.tianyi.steadydancer-gguf
                required_value=1
                bin="/opt/comfy/bin:$bin"
                comfy=/opt/tianyi/steadydancer-gguf
                runtime_env=(--shm-size=32g -e TIANYI_COMFY_ROOT="$comfy"
                             -e PYTHONPATH="$comfy/deps" -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-wan-dancer)
                required_label=io.github.aca-lab.tianyi.wan-dancer
                required_value=1
                wan_dancer=/opt/tianyi/wan-dancer
                dancer_deps=/opt/tianyi/wan22-torch25:/opt/tianyi/diffusers038:/opt/tianyi/skyreels-parallel:/opt/tianyi/humo/env/lib/python3.10/site-packages
                runtime_env=(--shm-size=32g -e PYTHONPATH="$wan_dancer:$wan_dancer/deps:$dancer_deps"
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-flexiact)
                required_label=io.github.aca-lab.tianyi.flexiact
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/flexiact:/opt/tianyi/yume-deps)
                ;;
            a100-cu124-opensora-v2)
                required_label=io.github.aca-lab.tianyi.opensora-v2
                required_value=1
                opensora=/opt/tianyi/opensora-v2
                opensora_deps=$opensora/deps:/opt/tianyi/flash-attn:/opt/tianyi/bnb0455:/opt/tianyi/kairos/deps:/opt/tianyi/longlive2/deps
                runtime_env=(--shm-size=32g -e PYTHONPATH="$opensora:$opensora_deps" -e OMP_NUM_THREADS=8
                             -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo)
                ;;
            a100-cu124-open-sora-plan-v13)
                required_label=io.github.aca-lab.tianyi.open-sora-plan-v13
                required_value=1
                opensora=/opt/tianyi/open-sora-plan-v13
                runtime_env=(-e PYTHONPATH="$opensora:$opensora/deps:/opt/tianyi/mova/deps:/opt/tianyi/pmrf/wandb"
                             -e WANDB_MODE=disabled -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-musev)
                required_label=io.github.aca-lab.tianyi.musev
                required_value=1
                musev=/opt/tianyi/musev
                musev_sources=$musev:$musev/MMCM:$musev/diffusers/src:$musev/controlnet_aux/src:$musev/ip-adapter
                musev_deps=$musev/deps:/opt/tianyi/tuneavideo/transformers426:/opt/tianyi/xformers-029p2:/opt/tianyi/humo/env/lib/python3.10/site-packages:/opt/tianyi/mediapipe-face:/opt/tianyi/ort1202
                runtime_env=(--shm-size=32g -e PYTHONPATH="$musev_sources:$musev_deps" -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)
                ;;
            a100-cu124-trackdiffusion)
                required_label=io.github.aca-lab.tianyi.trackdiffusion
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/trackdiffusion/third_party/diffusers/src:/opt/tianyi/trackdiffusion:/opt/tianyi/trackdiffusion/deps
                             -e ADD_INS_EMBED=true -e open_time_embedding=learnable_frame -e open_box_attn=disable
                             -e dynamic_size=disable -e enc_only=false -e dec_only=false -e injector_on=dec_fuse
                             -e self_on=false -e track_query=false)
                ;;
            a100-cu124-dreamomni2-gguf|a100-cu124-llama-mtmd)
                required_label=io.github.aca-lab.tianyi.${profile#a100-cu124-}
                required_value=1
                nvidia=/opt/python310/lib/python3.10/site-packages/nvidia
                libs=/opt/tianyi/llama-vision:$nvidia/cuda_runtime/lib:$nvidia/cublas/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib
                runtime_env=(-e LD_LIBRARY_PATH="$libs")
                if [[ "$profile" == a100-cu124-dreamomni2-gguf ]]; then
                    runtime_env+=(-e PYTHONPATH=/opt/tianyi/dreamomni2)
                fi
                ;;
            a100-cu124-dreamomni2)
                required_label=io.github.aca-lab.tianyi.dreamomni2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dreamomni2:/opt/tianyi/transformers457)
                ;;
            a100-cu124-linum-v2)
                required_label=io.github.aca-lab.tianyi.linum-v2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/linum-v2)
                ;;
            a100-cu124-cinescale)
                required_label=io.github.aca-lab.tianyi.cinescale
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/cinescale:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-harmonizer|a100-cu124-fixer)
                required_label=io.github.aca-lab.tianyi.harmonizer
                required_value=1
                te=/opt/tianyi/transformer-engine
                nvidia=/opt/python310/lib/python3.10/site-packages/nvidia
                libs="$te:$nvidia/cudnn/lib:$nvidia/cuda_nvrtc/lib:$nvidia/cublas/lib:$nvidia/cuda_runtime/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib"
                if [[ "$profile" == a100-cu124-fixer ]]; then
                    required_label=io.github.aca-lab.tianyi.fixer
                    runtime_env=(-e PYTHONPATH="/opt/tianyi/fixer/src:$te:/opt/tianyi/fixer/deps:/opt/tianyi/flash-attn"
                                 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)
                else
                    runtime_env=(-e PYTHONPATH="$te" -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1)
                fi
                runtime_env+=(-e LD_LIBRARY_PATH="$libs")
                ;;
            a100-cu124-kandinsky-5)
                required_label=io.github.aca-lab.tianyi.kandinsky-5
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kandinsky-5:/opt/tianyi/transformers457:/opt/tianyi/sana-video-deps
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-hunyuan-video15)
                required_label=io.github.aca-lab.tianyi.hunyuan-video15
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuan-video15:/opt/tianyi/hunyuan-video15/deps:/opt/tianyi/diffusers039:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-hunyuan-video15-t2v)
                required_label=io.github.aca-lab.tianyi.hunyuan-video15-t2v
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/hunyuan-video15:/opt/tianyi/hunyuan-video15/t2v-deps:/opt/tianyi/transformers457:/opt/tianyi/diffusers035:/opt/tianyi/hunyuanimage21:/opt/tianyi/hunyuan-video15/deps)
                ;;
            a100-cu124-yume-i2v-540p)
                required_label=io.github.aca-lab.tianyi.yume-i2v-540p
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/yume-i2v-540p:/opt/tianyi/flash-attn:/opt/tianyi/yume-deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-yume-5b)
                required_label=io.github.aca-lab.tianyi.yume-5b
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/yume-5b:/opt/tianyi/wan22-torch25:/opt/tianyi/yume-deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-rolling-forcing)
                required_label=io.github.aca-lab.tianyi.rolling-forcing
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/rolling-forcing:/opt/tianyi/flash-attn
                             -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-puffin)
                required_label=io.github.aca-lab.tianyi.puffin
                required_value=1
                runtime_env=(--shm-size=12g -e PYTHONPATH=/opt/tianyi/puffin:/opt/tianyi/kairos/deps -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-show-1)
                required_label=io.github.aca-lab.tianyi.show-1
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/show-1:/opt/tianyi/diffusers019)
                ;;
            a100-cu124-zero123plus)
                required_label=io.github.aca-lab.tianyi.diffusers019
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers019)
                ;;
            a100-cu124-causal-forcing)
                required_label=io.github.aca-lab.tianyi.causal-forcing
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/causal-forcing:/opt/tianyi/wan22-torch25:/opt/tianyi/longlive2/deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-causvid)
                required_label=io.github.aca-lab.tianyi.causvid
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/causvid:/opt/tianyi/wan22-torch25)
                ;;
            a100-cu124-self-forcing)
                required_label=io.github.aca-lab.tianyi.self-forcing
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/longlive2/deps)
                ;;
            a100-cu124-hiar)
                required_label=io.github.aca-lab.tianyi.hiar
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/flash-attn)
                ;;
            a100-cu124-self-gradient-forcing)
                required_label=io.github.aca-lab.tianyi.self-gradient-forcing
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers457:/opt/tianyi/flash-attn:/opt/tianyi/longlive2/deps)
                ;;
            a100-cu124-nava)
                required_label=io.github.aca-lab.tianyi.nava
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nava:/opt/tianyi/nava/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-void|a100-cu124-void-score)
                required_label=io.github.aca-lab.tianyi.void
                required_value=1
                bin="/opt/tianyi/vincie/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/void:/opt/tianyi/void/deps:/opt/tianyi/diffusers039:/opt/tianyi/transformers457:/opt/tianyi/swiftvr)
                if [ "$profile" = a100-cu124-void-score ]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-photomaker-v1)
                required_label=io.github.aca-lab.tianyi.photomaker
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/photomaker:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages)
                ;;
            a100-cu124-photomaker)
                required_label=io.github.aca-lab.tianyi.photomaker
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/photomaker:/opt/tianyi/diffusers039:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-scenedreamer)
                required_label=io.github.aca-lab.tianyi.scenedreamer
                required_value=1
                scene=/opt/tianyi/scenedreamer
                runtime_env=(-e PYTHONPATH="$scene:$scene/deps:$scene/gridencoder:$scene/imaginaire/model_utils/gancraft/voxlib:$scene/imaginaire/third_party/upfirdn2d:$scene/imaginaire/third_party/bias_act"
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
                ;;
            a100-cu124-imagedream)
                required_label=io.github.aca-lab.tianyi.imagedream
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/imagedream:/opt/tianyi/imagedream/scripts:/opt/tianyi/imagedream/deps:/opt/tianyi/imagedream-diffusers:/opt/tianyi/lightning19
                             -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-imagedream-diffusers)
                required_label=io.github.aca-lab.tianyi.imagedream-diffusers
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/imagedream-diffusers:/opt/tianyi/lgm/deps
                             -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-vista)
                required_label=io.github.aca-lab.tianyi.vista
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/vista/src:/opt/tianyi/vista/deps:/opt/tianyi/lightning19
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-vista-score)
                use_gpu=false
                runtime_env=(-e PYTHONPATH=/opt/tianyi/skimage025)
                ;;
            a100-cu124-motionstreamer|a100-cu124-motionstreamer-score)
                required_label=io.github.aca-lab.tianyi.motionstreamer
                required_value=1
                motion_root=/opt/tianyi/motionstreamer
                runtime_env=(-e PYTHONPATH="$motion_root/src/Evaluator_272:$motion_root/src:$motion_root/deps"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e TOKENIZERS_PARALLELISM=false)
                if [[ "$profile" == a100-cu124-motionstreamer-score ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-imdb2-score)
                required_label=io.github.aca-lab.tianyi.imdb2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/imdb2/deps)
                use_gpu=false
                ;;
            a100-cu124-gigatime)
                required_label=io.github.aca-lab.tianyi.gigatime
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/gigatime/scripts)
                ;;
            a100-cu124-renderformer|a100-cu124-renderformer-cpu)
                required_label=io.github.aca-lab.tianyi.renderformer
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/renderformer:/opt/tianyi/renderformer/scene_processor:/opt/tianyi/renderformer/deps
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                if [ "$profile" = a100-cu124-renderformer-cpu ]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-cobra|a100-cu124-cobra-preprocess)
                required_label=io.github.aca-lab.tianyi.cobra
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cobra:/opt/tianyi/cobra/diffusers/src
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
                if [ "$profile" = a100-cu124-cobra-preprocess ]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-instantid)
                required_label=io.github.aca-lab.tianyi.instantid
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/instantid:/opt/tianyi/diffusers039:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages)
                ;;
            a100-cu124-liveportrait|a100-cu124-liveportrait-score)
                required_label=io.github.aca-lab.tianyi.liveportrait
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/liveportrait:/opt/tianyi/liveportrait/deps:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages)
                if [ "$profile" = a100-cu124-liveportrait-score ]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-sv3d)
                required_label=io.github.aca-lab.tianyi.sv3d
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sv3d:/opt/tianyi/sv3d/deps:/opt/tianyi/xformers-029p2:/opt/tianyi/kolors-inpaint)
                ;;
            a100-cu124-sdxl-watermark)
                required_label=io.github.aca-lab.tianyi.sv3d
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sv3d/deps)
                ;;
            a100-cu124-mediapipe-face|a100-cu124-mediapipe-face-eval)
                required_label=io.github.aca-lab.tianyi.mediapipe-face
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mediapipe-face:/opt/tianyi/controlnet-aux010:/opt/tianyi/flux-inpaint0302)
                if [[ "$profile" == a100-cu124-mediapipe-face-eval ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-shape-vqvae)
                required_label=io.github.aca-lab.tianyi.shape-vqvae
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/shape-vqvae:/opt/tianyi/dora-render)
                ;;
            a100-cu124-facexlib)
                required_label=io.github.aca-lab.tianyi.facexlib
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/facexlib)
                ;;
            a100-cu124-hunyuanimage21)
                required_label=io.github.aca-lab.tianyi.hunyuanimage21
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuanimage21:/opt/tianyi/deepfloyd-if:/opt/tianyi/transformers-4.56:/opt/tianyi/flash-attn
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-vbvr-ltx23)
                required_label=io.github.aca-lab.tianyi.vbvr-ltx23
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vbvr-ltx23:/opt/tianyi/transformers457:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/nava/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-pusa-wan22)
                required_label=io.github.aca-lab.tianyi.pusa-wan22
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pusa/PusaV1:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-dreammat)
                required_label=io.github.aca-lab.tianyi.dreammat
                required_value=1
                bin="/opt/blender-3.1.2:$bin"
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/gdown)
                ;;
            a100-cu124-zenctrl)
                required_label=io.github.aca-lab.tianyi.zenctrl
                required_value=1
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/zenctrl:/opt/tianyi/gdown:/opt/tianyi/zenctrl/deps)
                ;;
            a100-cu124-ominicontrol)
                required_label=io.github.aca-lab.tianyi.ominicontrol
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ominicontrol:/opt/tianyi/ominicontrol/diffusers/src)
                ;;
            a100-cu124-ominicontrol-eval)
                required_label=io.github.aca-lab.tianyi.ominicontrol
                required_value=1
                use_gpu=false
                runtime_env=(-e PYTHONPATH=/opt/tianyi/yahoo-background:/opt/tianyi/pixart-caption)
                ;;
            a100-cu124-sv3d-eval)
                use_gpu=false
                runtime_env=(-e PYTHONPATH=/opt/tianyi/yahoo-background:/opt/tianyi/pixart-caption)
                ;;
            a100-cu124-lumen)
                required_label=io.github.aca-lab.tianyi.lumen
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lumen:/opt/tianyi/tooncomposer/deps:/opt/tianyi/swiftvr:/opt/tianyi/flash-attn
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-tooncomposer|a100-cu124-diffsynth117)
                required_label=io.github.aca-lab.tianyi.tooncomposer
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/tooncomposer:/opt/tianyi/tooncomposer/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-numpy226)
                required_label=io.github.aca-lab.tianyi.numpy226
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/numpy226)
                ;;
            a100-cu124-qr-art)
                required_label=io.github.aca-lab.tianyi.qr-art
                required_value=1
                use_gpu=false
                ;;
            a100-cu124-cosmos3)
                required_label=io.github.aca-lab.tianyi.cosmos-predict2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/diffusers039
                             -e TORCH_COMPILE_DISABLE=1 -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-cosmos-predict2)
                required_label=io.github.aca-lab.tianyi.cosmos-predict2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-cosmos-predict2-torch25)
                required_label=io.github.aca-lab.tianyi.cosmos-predict2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers457:/opt/tianyi/wan22-torch25:/opt/tianyi/cosmos-predict2)
                ;;
            a100-cu124-cosmos-reason1)
                required_label=io.github.aca-lab.tianyi.cosmos-reason1
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cosmos-reason1:/opt/tianyi/cosmos-reason1/deps
                             -e FORCE_QWENVL_VIDEO_READER=decord -e TOKENIZERS_PARALLELISM=false
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-cosmos-h-surgical)
                required_label=io.github.aca-lab.tianyi.cosmos-h-surgical
                required_value=1
                source=/opt/tianyi/cosmos-h-surgical
                te=/opt/tianyi/transformer-engine
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                nvidia=/opt/python310/lib/python3.10/site-packages/nvidia
                runtime_env=(--shm-size=16g -e COSMOS_INTERNAL=1 -e WANDB_MODE=offline
                             -e WANDB_DIR=/outputs -e NO_ALBUMENTATIONS_UPDATE=1
                             -e CUDA_HOME="$nvidia/cuda_nvrtc"
                             -e TOKENIZERS_PARALLELISM=false
                             -e PYTHONPATH="$source:$source/packages/cosmos-cuda:$source/packages/cosmos-oss:$source/deps:$te:/opt/tianyi/fixer/deps:/opt/tianyi/flash-attn"
                             -e LD_LIBRARY_PATH="$te:$nvidia/cudnn/lib:$nvidia/cuda_nvrtc/lib:$nvidia/cublas/lib:$nvidia/cuda_runtime/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64")
                ;;
            a100-cu124-sd35-native)
                required_label=io.github.aca-lab.tianyi.sd35-native
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sd35-native)
                ;;
            a100-cu124-dfloat11)
                required_label=io.github.aca-lab.tianyi.dfloat11
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dfloat11:/opt/tianyi/dfloat11/python)
                ;;
            a100-cu124-sd35-large-tensorrt)
                required_label=io.github.aca-lab.tianyi.sd35-large-tensorrt
                required_value=1
                bin="/opt/tianyi/sd35-large-tensorrt/deps/bin:$bin"
                runtime_env=(--shm-size=4g
                             -e PYTHONPATH=/opt/tianyi/sd35-large-tensorrt/source:/opt/tianyi/sd35-large-tensorrt/deps
                             -e LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-sdxl-tensorrt)
                required_label=io.github.aca-lab.tianyi.sdxl-tensorrt
                required_value=1
                bin="/opt/tianyi/sdxl-tensorrt/env/bin:$bin"
                runtime_env=(--shm-size=4g -e PYTHONPATH=/opt/tianyi/sdxl-tensorrt)
                ;;
            a100-cu124-svd-xt-tensorrt)
                required_label=io.github.aca-lab.tianyi.svd-xt-tensorrt
                required_value=1
                svd=/opt/tianyi/svd-xt-tensorrt
                libs=$svd/deps/tensorrt_libs:/opt/tianyi/tf-cudnn8/nvidia/cudnn/lib:/usr/local/cuda-12.4/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
                runtime_env=(--shm-size=32g -e PYTHONPATH="$svd:$svd/deps" -e LD_LIBRARY_PATH="$libs")
                ;;
            a100-cu124-sdxl-turbo-tensorrt)
                required_label=io.github.aca-lab.tianyi.sdxl-turbo-tensorrt
                required_value=1
                svd=/opt/tianyi/svd-xt-tensorrt
                libs=$svd/deps/tensorrt_libs:/opt/tianyi/tf-cudnn8/nvidia/cudnn/lib:/usr/local/cuda-12.4/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
                runtime_env=(--shm-size=32g -e PYTHONPATH="/opt/tianyi/sdxl-turbo-tensorrt:$svd:/opt/python310/lib/python3.10/site-packages:$svd/deps"
                             -e LD_LIBRARY_PATH="$libs")
                ;;
            a100-cu124-svi-wan22)
                required_label=io.github.aca-lab.tianyi.svi-wan22
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/svi-wan22:/opt/tianyi/krea2-diffsynth/deps)
                ;;
            a100-cu124-psi-05)
                required_label=io.github.aca-lab.tianyi.psi-05
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/skyreels-parallel:/opt/tianyi/psi-05-deps
                             -e TORCH_COMPILE_DISABLE=1 -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-diffusion-as-shader)
                required_label=io.github.aca-lab.tianyi.diffusion-as-shader
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/diffusion-as-shader -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-dreamx-world)
                required_label=io.github.aca-lab.tianyi.dreamx-world
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dreamx-world:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-dreamx-world-cam)
                required_label=io.github.aca-lab.tianyi.dreamx-world-cam
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dreamx-world:/opt/tianyi/flash-attn:/opt/python310/lib/python3.10/site-packages:/opt/tianyi/skyreels-parallel)
                ;;
            a100-cu124-image-gen-aux)
                required_label=io.github.aca-lab.tianyi.image-gen-aux
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/image-gen-aux/src)
                ;;
            a100-cu124-dreamcube)
                runtime_env=(-e OPENCV_IO_ENABLE_OPENEXR=1)
                set -- bash /workspace/tianyi/models/dreamcube/author_source.sh "$@"
                ;;
            a100-cu124-ctm)
                required_label=io.github.aca-lab.tianyi.ctm
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ctm/code:/opt/tianyi/ctm/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-candle-video)
                required_label=io.github.aca-lab.tianyi.candle-video
                required_value=1
                nvidia=/opt/python310/lib/python3.10/site-packages/nvidia
                runtime_env=(-e LD_LIBRARY_PATH="$nvidia/cudnn/lib:$nvidia/cuda_runtime/lib:$nvidia/cublas/lib:$nvidia/curand/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib")
                ;;

            a100-cu124-live2diff)
                required_label=io.github.aca-lab.tianyi.live2diff
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/live2diff:/opt/tianyi/live2diff/deps)
                ;;
            a100-cu124-minisora)
                required_label=io.github.aca-lab.tianyi.minisora
                required_value=1
                bin=/opt/tianyi/minisora/python/bin
                runtime_env=(-e PYTHONPATH=/opt/tianyi/minisora/src)
                ;;
            a100-cu124-nitro-e)
                required_label=io.github.aca-lab.tianyi.nitro-e
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nitro-e:/opt/tianyi/nitro-e/deps:/opt/tianyi/allegro-caption)
                ;;
            a100-cu124-i1)
                required_label=io.github.aca-lab.tianyi.i1
                required_value=1
                bin=/opt/tianyi/i1/venv/bin
                runtime_env=(-e PYTHONPATH=/opt/tianyi/i1)
                ;;
            a100-cu124-svg-t2i)
                required_label=io.github.aca-lab.tianyi.svg-t2i
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/svg-t2i:/opt/tianyi/svg-t2i/deps:/opt/tianyi/diffusers039:/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-lumina-mgpt)
                required_label=io.github.aca-lab.tianyi.lumina-mgpt
                required_value=1
                GPU_ID=${GPU_ID:-0,1}
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lumina-mgpt/lumina_mgpt:/opt/tianyi/lumina-mgpt/lumina_mgpt/generate_examples:/opt/tianyi/lumina-mgpt:/opt/tianyi/lumina-mgpt/deps)
                ;;
            a100-cu124-rudalle)
                required_label=io.github.aca-lab.tianyi.rudalle
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/rudalle:/opt/tianyi/rudalle/deps)
                ;;
            a100-cu124-nextstep)
                required_label=io.github.aca-lab.tianyi.nextstep
                required_value=2
                bin=/opt/tianyi/nextstep/python/bin
                runtime_env=(-e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-krea-modular)
                required_label=io.github.aca-lab.tianyi.krea-modular
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/krea_modular)
                ;;
            a100-cu124-deepfloyd-if)
                required_label=io.github.aca-lab.tianyi.deepfloyd-if
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/deepfloyd-if:/opt/tianyi/unipic)
                ;;
            a100-cu124-dat)
                required_label=io.github.aca-lab.tianyi.dat
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dat:/opt/tianyi/skimage025)
                ;;
            a100-cu124-rit)
                required_label=io.github.aca-lab.tianyi.rit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/rit)
                ;;
            a100-cu124-spectral-forcing)
                required_label=io.github.aca-lab.tianyi.spectral-forcing
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/spectral-forcing)
                ;;
            a100-cu124-facm)
                required_label=io.github.aca-lab.tianyi.facm
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/facm)
                ;;
            a100-cu124-terdit)
                required_label=io.github.aca-lab.tianyi.terdit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/terdit:/opt/tianyi/terdit/fairscale:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-aim)
                required_label=io.github.aca-lab.tianyi.aim
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/aim:/opt/tianyi/aim/deps -e OMP_NUM_THREADS=4 -e TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu)
                ;;
            a100-cu124-r3gan)
                required_label=io.github.aca-lab.tianyi.r3gan
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/r3gan)
                ;;
            a100-cu124-vec2face)
                required_label=io.github.aca-lab.tianyi.vec2face
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vec2face -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-aurasr)
                required_label=io.github.aca-lab.tianyi.aurasr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/aura-sr)
                ;;
            a100-cu124-sana-image)
                required_label=io.github.aca-lab.tianyi.sana-image
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sana:/opt/tianyi/sana-deps:/opt/tianyi/native-gemma-deps:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-sana-video)
                required_label=io.github.aca-lab.tianyi.sana-video
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sana:/opt/tianyi/sana-deps:/opt/tianyi/native-gemma-deps:/opt/tianyi/sana-video-deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-sana-wm)
                required_label=io.github.aca-lab.tianyi.sana-wm
                required_value=1
                sana_deps=/opt/tianyi/sana-deps:/opt/tianyi/native-gemma-deps:/opt/tianyi/diffusers038:/opt/tianyi/transformers457
                runtime_env=(-e PYTHONPATH="/opt/tianyi/sana-wm:$sana_deps" -e SANA_WM_REFINER_FP8_STORAGE=1)
                ;;
            a100-cu124-pixeldit-c2i)
                required_label=io.github.aca-lab.tianyi.pixeldit-c2i
                required_value=1
                bin="/opt/tianyi/pixeldit/c2i-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pixeldit)
                ;;
            a100-cu124-pixnerd)
                required_label=io.github.aca-lab.tianyi.pixnerd
                required_value=1
                bin="/opt/tianyi/pixeldit/c2i-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/pixnerd:/opt/tianyi/pixnerd/deps)
                ;;
            a100-cu124-lightningdit)
                required_label=io.github.aca-lab.tianyi.lightningdit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lightningdit:/opt/tianyi/huggingnft)
                ;;
            a100-cu124-pid)
                required_label=io.github.aca-lab.tianyi.pid
                required_value=1
                bin="/opt/tianyi/pid/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pid:/opt/tianyi/skimage025 -e WANDB_MODE=disabled)
                ;;
            a100-cu124-pixeldit)
                required_label=io.github.aca-lab.tianyi.pixeldit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pixeldit:/opt/tianyi/pixeldit/t2i:/opt/tianyi/native-gemma-deps)
                ;;
            a100-cu124-emu35)
                required_label=io.github.aca-lab.tianyi.emu35
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/emu35)
                ;;
            a100-cu124-emu35-image)
                required_label=io.github.aca-lab.tianyi.emu35-image
                required_value=1
                GPU_ID=${GPU_ID:-0,1,2}
                runtime_env=(-e PYTHONPATH=/opt/tianyi/emu35-image:/opt/tianyi/skyreels-parallel:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-da3)
                required_label=io.github.aca-lab.tianyi.da3
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/da3:/opt/tianyi/da3/src)
                ;;
            a100-cu124-geoquery)
                required_label=io.github.aca-lab.tianyi.geoquery
                required_value=1
                root_dir=/opt/tianyi/geoquery
                cuda_dir=/opt/tianyi/cuda-12.4-runtime
                runtime_env=(-e PYTHONPATH="$root_dir/python:$root_dir/runtime:$root_dir:$root_dir/src:/opt/tianyi/da3:/opt/tianyi/da3/src"
                             -e CUDA_HOME="$cuda_dir" -e CUDA_PATH="$cuda_dir"
                             -e LD_LIBRARY_PATH="$cuda_dir/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
                ;;
            a100-cu124-dsine)
                required_label=io.github.aca-lab.tianyi.dsine
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dsine -e OMP_NUM_THREADS=4)
                set -- bash /workspace/tianyi/models/dsine/author_source.sh "$@"
                ;;
            a100-cu124-vgg-ttt)
                required_label=io.github.aca-lab.tianyi.vgg-ttt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vgg-ttt -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-monst3r)
                required_label=io.github.aca-lab.tianyi.monst3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/monst3r)
                ;;
            a100-cu124-dvlt)
                required_label=io.github.aca-lab.tianyi.dvlt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dvlt:/opt/tianyi/dvlt/src -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-hunyuanworld-mirror)
                required_label=io.github.aca-lab.tianyi.hunyuanworld-mirror
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuanworld-mirror -e OMP_NUM_THREADS=4)
                set -- bash /workspace/tianyi/models/hunyuanworld_mirror/author_source.sh "$@"
                ;;
            a100-cu124-stream3r)
                required_label=io.github.aca-lab.tianyi.stream3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stream3r)
                ;;
            a100-cu124-mast3r)
                required_label=io.github.aca-lab.tianyi.mast3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mast3r -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-mv-dust3r)
                required_label=io.github.aca-lab.tianyi.mv-dust3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mv-dust3r -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-streamvggt)
                required_label=io.github.aca-lab.tianyi.streamvggt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/streamvggt/src)
                ;;
            a100-cu124-ldm3d-sr)
                required_label=io.github.aca-lab.tianyi.ldm3d-sr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ldm3d-sr -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-slam3r)
                required_label=io.github.aca-lab.tianyi.slam3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/slam3r -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-openlrm)
                required_label=io.github.aca-lab.tianyi.openlrm
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/openlrm -e XFORMERS_DISABLED=1)
                ;;
            a100-cu124-align3r)
                required_label=io.github.aca-lab.tianyi.align3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/align3r:/opt/tianyi/align3r/third_party/ml-depth-pro/src:/opt/tianyi/align3r/deps -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-hunyuan3d2)
                required_label=io.github.aca-lab.tianyi.hunyuan3d2
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuan3d2:/opt/tianyi/skimage025)
                ;;
            a100-cu124-hunyuan3d21)
                required_label=io.github.aca-lab.tianyi.hunyuan3d21
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuan3d21/hy3dshape:/opt/tianyi/skimage025)
                ;;
            a100-cu124-ultrashape)
                required_label=io.github.aca-lab.tianyi.ultrashape
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ultrashape:/opt/tianyi/ultrashape/deps:/opt/tianyi/hy3d-bench:/opt/tianyi/hy3d-bench/deps:/opt/tianyi/flash-attn:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-triposg)
                required_label=io.github.aca-lab.tianyi.triposg
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/triposg:/opt/tianyi/triposg/scripts:/opt/tianyi/triposg/deps:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-partcrafter)
                required_label=io.github.aca-lab.tianyi.partcrafter
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/partcrafter:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-spar3d)
                required_label=io.github.aca-lab.tianyi.spar3d
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=16g -e ALPHA_CLIP_PATH=/root/.cache/torch/alpha_clip
                    -e PYTHONPATH=/opt/tianyi/stable-point-aware-3d:/opt/tianyi/stable-point-aware-3d/alphaclip:/opt/tianyi/stable-point-aware-3d/deps)
                ;;
            a100-cu124-sf3d)
                required_label=io.github.aca-lab.tianyi.sf3d
                required_value=1
                bin="/opt/tianyi/stable-fast-3d/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stable-fast-3d)
                ;;
            a100-cu124-lgm)
                required_label=io.github.aca-lab.tianyi.lgm
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/lgm:/opt/tianyi/lgm/deps)
                ;;
            a100-cu124-pixal3d)
                required_label=io.github.aca-lab.tianyi.pixal3d
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/pixal3d:/opt/tianyi/pixal3d/deps:/opt/tianyi/trellis2/deps:/opt/tianyi/flash-attn:/opt/tianyi/u2net
                             -e ATTN_BACKEND=flash_attn -e SPARSE_CONV_BACKEND=flex_gemm -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e FLEX_GEMM_AUTOTUNE_CACHE_PATH=/root/.cache/torch/pixal3d_flex_gemm.json)
                ;;
            a100-cu124-trellis2)
                required_label=io.github.aca-lab.tianyi.trellis2
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/trellis2:/opt/tianyi/trellis2/deps:/opt/tianyi/trellis2/download:/opt/tianyi/flash-attn
                             -e ATTN_BACKEND=flash_attn -e SPARSE_CONV_BACKEND=flex_gemm -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-hy3d-bench)
                required_label=io.github.aca-lab.tianyi.hy3d-bench
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hy3d-bench:/opt/tianyi/hy3d-bench/deps:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-mvsplat)
                required_label=io.github.aca-lab.tianyi.mvsplat
                required_value=1
                bin="/opt/tianyi/turbodiffusion/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mvsplat:/opt/tianyi/mvsplat/deps:/opt/tianyi/pixelsplat/env/lib/python3.10/site-packages:/opt/tianyi/skimage025
                    -e WANDB_MODE=disabled -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-pixelsplat)
                required_label=io.github.aca-lab.tianyi.pixelsplat
                required_value=1
                bin="/opt/tianyi/pixelsplat/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pixelsplat:/opt/tianyi/skimage025 -e WANDB_MODE=disabled -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-human3r)
                required_label=io.github.aca-lab.tianyi.human3r
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/human3r:/opt/tianyi/human3r/src:/opt/tianyi/human3r/deps -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e PYTHONHASHSEED=42)
                ;;
            a100-cu124-pi3|a100-cu124-pi3-eval)
                required_label=io.github.aca-lab.tianyi.pi3
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pi3:/opt/tianyi/vggt:/opt/tianyi/parquet19 -e OMP_NUM_THREADS=4)
                if [[ "$profile" == a100-cu124-pi3-eval ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-freesplatter)
                required_label=io.github.aca-lab.tianyi.freesplatter
                required_value=1
                runtime_env=(--shm-size=8g -e OMP_NUM_THREADS=4
                             -e PYTHONPATH=/opt/tianyi/freesplatter:/opt/tianyi/lgm/deps:/opt/tianyi/xformers-029p2:/opt/tianyi/parquet19)
                ;;
            a100-cu124-fast3r)
                required_label=io.github.aca-lab.tianyi.fast3r
                required_value=1
                runtime_env=(-e OMP_NUM_THREADS=4
                             -e PYTHONPATH=/opt/tianyi/fast3r:/opt/tianyi/fast3r/deps:/opt/tianyi/parquet19)
                ;;
            a100-cu124-reloc3r)
                required_label=io.github.aca-lab.tianyi.reloc3r
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/reloc3r:/opt/tianyi/parquet19 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-vggsfm)
                required_label=io.github.aca-lab.tianyi.vggsfm
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/tianyi/kolors-inpaint:/opt/tianyi/parquet19)
                ;;
            a100-cu124-vggt)
                required_label=io.github.aca-lab.tianyi.vggt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vggt:/opt/tianyi/parquet19 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-object-vggt)
                required_label=io.github.aca-lab.tianyi.object-vggt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/object-vggt -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-dora-render)
                required_label=io.github.aca-lab.tianyi.dora-render
                required_value=1
                use_gpu=false
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dora-render -e PYOPENGL_PLATFORM=egl -e LIBGL_ALWAYS_SOFTWARE=1)
                ;;
            a100-cu124-omnivggt)
                required_label=io.github.aca-lab.tianyi.omnivggt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/omnivggt -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-mapanything)
                required_label=io.github.aca-lab.tianyi.mapanything
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mapanything:/opt/tianyi/mapanything/deps -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-bitdance)
                required_label=io.github.aca-lab.tianyi.bitdance
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bitdance:/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-hidream-o1)
                required_label=io.github.aca-lab.tianyi.hidream-o1
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hidream-o1:/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-hidream-o1-fp8)
                required_label=io.github.aca-lab.tianyi.hidream-o1
                required_value=1
                runtime_env=(-e FA_VERSION=auto -e PYTHONPATH=/opt/tianyi/hidream-o1-fp8:/opt/tianyi/transformers457)
                ;;
            a100-cu124-fastwan-qad)
                required_label=io.github.aca-lab.tianyi.fastwan-qad
                required_value=1
                runtime_env=(--shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False -e PYTHONPATH=/opt/tianyi/fastwan-qad:/opt/tianyi/fastwan-full:/opt/tianyi/fastwan-deps)
                ;;
            a100-cu124-fastwan-vsa)
                required_label=io.github.aca-lab.tianyi.fastwan-vsa
                required_value=1
                runtime_env=(--shm-size=16g --cap-add=SYS_PTRACE -e TORCHINDUCTOR_CACHE_DIR=/tmp/fastwan-inductor -e PYTHONPATH=/opt/tianyi/fastwan-vsa:/opt/tianyi/fastwan-deps:/opt/tianyi/fastwan-vsa/fastvideo-kernel/python)
                ;;
            a100-cu124-fastwan-full)
                required_label=io.github.aca-lab.tianyi.fastwan-full
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/fastwan-full:/opt/tianyi/fastwan-deps)
                ;;
            a100-cu124-sd35-small)
                required_label=io.github.aca-lab.tianyi.sd35-small
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sd35-small)
                ;;
            a100-cu124-flash-sd3)
                required_label=io.github.aca-lab.tianyi.flash-sd3
                required_value=1
                ;;
            a100-cu124-video-as-prompt)
                required_label=io.github.aca-lab.tianyi.video-as-prompt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/video-as-prompt/diffusers/src)
                ;;
            a100-cu124-step1x-i1258)
                required_label=io.github.aca-lab.tianyi.step1x-i1258
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/step1x-i1258:/opt/tianyi/wan22-torch25:/opt/tianyi/skyreels-parallel)
                ;;
            a100-cu124-wan22-a14b)
                required_label=io.github.aca-lab.tianyi.wan22-a14b
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/wan22-torch25:/opt/tianyi/wan22-a14b:/opt/tianyi/diffusers038
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-wan-alpha-v1|a100-cu124-wan-alpha-v2)
                wan_alpha=${profile#a100-cu124-}
                required_label="io.github.aca-lab.tianyi.$wan_alpha"
                required_value=1
                runtime_env=(-e PYTHONPATH="/opt/tianyi/$wan_alpha":/opt/python310/lib/python3.10/site-packages:/opt/tianyi/skyreels-parallel:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-morphic-frames-to-video)
                required_label=io.github.aca-lab.tianyi.morphic-frames-to-video
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/morphic-frames-to-video:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-wan22-animate|a100-cu124-wan22-animate-cpu)
                required_label=io.github.aca-lab.tianyi.wan22-animate
                required_value=1
                animate=/opt/tianyi/wan22-animate
                if [ "$profile" = a100-cu124-wan22-animate-cpu ]; then
                    use_gpu=false
                fi
                runtime_env=(--shm-size=32g -e PYTHONPATH="$animate:$animate/deps:$animate/wan/modules/animate/preprocess:/opt/tianyi/wan22-torch25:/opt/tianyi/diffusers038:/opt/tianyi/ort1202:/opt/tianyi/yume-deps:/opt/tianyi/humo/env/lib/python3.10/site-packages"
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
                ;;
            a100-cu124-reactivegwm)
                required_label=io.github.aca-lab.tianyi.reactivegwm
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/pandas:/opt/tianyi/parquet19:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-wan22-native)
                required_label=io.github.aca-lab.tianyi.wan22-native
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan22:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-catvton)
                required_label=io.github.aca-lab.tianyi.catvton
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/catvton)
                ;;
            a100-cu124-modelscope142)
                required_label=io.github.aca-lab.tianyi.modelscope142
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/modelscope142 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1)
                ;;
            a100-cu124-tensorflow217)
                required_label=io.github.aca-lab.tianyi.tensorflow217
                required_value=1
                bin="/opt/tensorflow217/bin:$bin"
                runtime_env=(-e LD_LIBRARY_PATH=/opt/tianyi/tensorflow-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-tensorflow220)
                required_label=io.github.aca-lab.tianyi.tensorflow220
                required_value=1
                bin="/opt/tensorflow220/bin:$bin"
                libs=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
                for lib in cublas cuda_runtime cuda_cupti cuda_nvrtc cudnn cufft curand cusolver cusparse nccl nvjitlink nvtx; do
                    libs="$libs:/usr/local/lib/python3.8/dist-packages/nvidia/$lib/lib"
                done
                runtime_env=(-e LD_LIBRARY_PATH="$libs")
                ;;
            a100-cu124-tuneavideo-018|a100-cu124-tuneavideo-018-tr426)
                required_label=io.github.aca-lab.tianyi.tuneavideo018
                required_value=1
                tune_path=/opt/tianyi/tuneavideo/source018:/opt/tianyi/tuneavideo/diffusers018
                if [ "$profile" = a100-cu124-tuneavideo-018-tr426 ]; then
                    tune_path=$tune_path:/opt/tianyi/tuneavideo/transformers426
                fi
                runtime_env=(-e PYTHONPATH="$tune_path")
                ;;
            a100-cu124-flashvsr)
                required_label=io.github.aca-lab.tianyi.flashvsr
                required_value=1
                bin="/opt/tianyi/flashvsr/env/bin:$bin"
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/flashvsr:/opt/tianyi/flashvsr/examples/WanVSR -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-asasr)
                required_label=io.github.aca-lab.tianyi.asasr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/asasr:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-invsr)
                required_label=io.github.aca-lab.tianyi.invsr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/invsr/src:/opt/tianyi/invsr:/opt/tianyi/invsr/deps:/opt/tianyi/skimage025 -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-seedvr2-comfy-stills)
                required_label=io.github.aca-lab.tianyi.seedvr2-comfy-stills
                required_value=1
                runtime_env=(--shm-size=24g -e PYTHONPATH=/opt/tianyi/diffusers038:/opt/tianyi/seedvr2-comfy/stills:/opt/tianyi/seedvr2-comfy/deps -e OMP_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-seedvr2-comfy)
                required_label=io.github.aca-lab.tianyi.seedvr2-comfy
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/seedvr2-comfy/deps)
                ;;
            a100-cu124-seedvr2-7b)
                required_label=io.github.aca-lab.tianyi.seedvr2-7b
                required_value=1
                bin="/opt/tianyi/seedvr2/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/seedvr2/rotary053:/opt/tianyi/seedvr2:/opt/tianyi/skimage025)
                ;;
            a100-cu124-seedvr2)
                required_label=io.github.aca-lab.tianyi.seedvr2
                required_value=1
                bin="/opt/tianyi/seedvr2/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/seedvr2:/opt/tianyi/skimage025)
                ;;
            a100-cu124-fancyvideo-i2v)
                required_label=io.github.aca-lab.tianyi.fancyvideo-i2v
                required_value=1
                bin="/opt/tianyi/fancyvideo-i2v/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fancyvideo-i2v:/opt/tianyi/skimage025)
                ;;
            a100-cu124-fancyvideo)
                required_label=io.github.aca-lab.tianyi.fancyvideo
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fancyvideo:/opt/tianyi/skimage025:/opt/tianyi/xformers-029p2:/opt/tianyi/skyreels-deps)
                ;;
            a100-cu124-animatelcm)
                required_label=io.github.aca-lab.tianyi.animatelcm
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/animatelcm:/opt/tianyi/tuneavideo/diffusers011)
                ;;
            a100-cu124-followyourpose|a100-cu124-followyourpose-eval)
                required_label=io.github.aca-lab.tianyi.followyourpose
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/followyourpose:/opt/tianyi/tuneavideo/diffusers011:/opt/tianyi/swiftvr)
                if [[ "$profile" == a100-cu124-followyourpose-eval ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-tuneavideo-011)
                required_label=io.github.aca-lab.tianyi.tuneavideo011
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/tuneavideo/source:/opt/tianyi/tuneavideo/diffusers011)
                ;;
            a100-cu124-hotshot)
                required_label=io.github.aca-lab.tianyi.hotshot
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hotshot)
                ;;
            a100-cu124-allegro-native)
                required_label=io.github.aca-lab.tianyi.allegro-native
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/allegro:/opt/tianyi/allegro-caption)
                ;;
            a100-cu124-allegro-caption)
                required_label=io.github.aca-lab.tianyi.allegro-caption
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/allegro-caption)
                ;;
            a100-cu124-step1x-final|a100-cu124-step1x-preview)
                required_label=io.github.aca-lab.tianyi.step1x
                required_value=1
                runtime_env=(-e PYTHONPATH="/opt/tianyi/${profile#a100-cu124-}/src:/opt/tianyi/transformers457")
                ;;
            a100-cu124-unipic)
                required_label=io.github.aca-lab.tianyi.unipic
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/unipic)
                ;;
            a100-cu124-onereward)
                required_label=io.github.aca-lab.tianyi.onereward
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/onereward:/opt/tianyi/diffusers040)
                ;;
            a100-cu124-stabledelight)
                required_label=io.github.aca-lab.tianyi.stabledelight
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stabledelight)
                ;;
            a100-cu124-segmoe)
                required_label=io.github.aca-lab.tianyi.segmoe
                required_value=1
                ;;
            a100-cu124-meissonic)
                required_label=io.github.aca-lab.tianyi.meissonic
                required_value=2
                ;;
            a100-cu124-drawatoon)
                required_label=io.github.aca-lab.tianyi.drawatoon
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039)
                ;;
            a100-cu124-f-lite)
                required_label=io.github.aca-lab.tianyi.f-lite
                required_value=1
                ;;
            a100-cu124-instantx-csgo)
                required_label=io.github.aca-lab.tianyi.instantx-csgo
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/instantx-csgo:/opt/tianyi/live2diff/deps)
                ;;
            a100-cu124-instantx-flux-ip-adapter)
                required_label=io.github.aca-lab.tianyi.instantx-flux-ip-adapter
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/instantx-flux-ip-adapter)
                ;;
            a100-cu124-deci-v1)
                required_label=io.github.aca-lab.tianyi.deci-v1
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/deci-v1)
                ;;
            a100-cu124-stablesr-turbo)
                required_label=io.github.aca-lab.tianyi.stablesr-turbo
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stablesr-turbo:/opt/tianyi/stablesr-turbo/deps:/opt/tianyi/lightning19:/opt/tianyi/videocrafter2/deps:/opt/tianyi/kolors-inpaint
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-diffbir-v1)
                required_label=io.github.aca-lab.tianyi.diffbir-v1
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffbir-v1:/opt/tianyi/diffbir-v1/python:/opt/tianyi/lightning19:/opt/tianyi/skimage025:/opt/tianyi/modelscope142)
                ;;
            a100-cu124-lightning19)
                required_label=io.github.aca-lab.tianyi.lightning19
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lightning19)
                ;;
            a100-cu124-diffusers-gguf)
                required_label=io.github.aca-lab.tianyi.diffusers-gguf
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/gguf)
                ;;
            a100-cu124-lightx-causal|a100-cu124-lightx-distill)
                required_label=io.github.aca-lab.tianyi.lightx-legacy
                required_value=1
                runtime_env=(-e PYTHONPATH="/opt/tianyi/lightx-${profile##*-}:/opt/tianyi/flash-attn:/opt/tianyi/lightx2v:/opt/tianyi/gguf:/opt/tianyi/diffusers038:/opt/tianyi/transformers457")
                ;;
            a100-cu124-lightx2v-hunyuan15)
                required_label=io.github.aca-lab.tianyi.lightx2v
                required_value=1
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false
                             -e PYTHONPATH=/opt/tianyi/lightx2v:/opt/tianyi/gguf:/opt/tianyi/diffusers038:/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-lightx2v)
                required_label=io.github.aca-lab.tianyi.lightx2v
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lightx2v:/opt/tianyi/gguf:/opt/tianyi/diffusers038:/opt/tianyi/transformers457)
                ;;
            a100-cu124-vace-preview)
                required_label=io.github.aca-lab.tianyi.vace-preview
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vace-preview/vace:/opt/tianyi/wan21:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-wan21-cli)
                required_label=io.github.aca-lab.tianyi.wan21-cli
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-wan21)
                required_label=io.github.aca-lab.tianyi.wan21
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan21:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-moviigen)
                required_label=io.github.aca-lab.tianyi.moviigen
                required_value=1
                GPU_ID=${GPU_ID:-0,1}
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/moviigen:/opt/tianyi/hunyuan-video-fp8:/opt/tianyi/ic-custom/deps
                             -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-wan-torchao)
                required_label=io.github.aca-lab.tianyi.torchao015
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/torchao015:/opt/tianyi/diffusers038:/opt/tianyi/transformers457)
                ;;
            a100-cu124-lumina-next)
                required_label=io.github.aca-lab.tianyi.lumina-next
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lumina-next:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-controlnet-aux003)
                required_label=io.github.aca-lab.tianyi.controlnet-aux003
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/controlnet-aux003)
                ;;
            a100-cu124-controlnet-aux010)
                required_label=io.github.aca-lab.tianyi.controlnet-aux010
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/controlnet-aux010)
                ;;
            a100-cu124-annotators)
                required_label=io.github.aca-lab.tianyi.annotators-openpose
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/annotators-openpose:/opt/tianyi/coco-keypoints)
                ;;
            a100-cu124-controlnet-aux007)
                required_label=io.github.aca-lab.tianyi.controlnet-aux007
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/controlnet-aux007)
                ;;
            a100-cu124-wan21-fun-lora)
                required_label=io.github.aca-lab.tianyi.wan22-fun
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/videox-fun)
                ;;
            a100-cu124-wan22-vace)
                required_label=io.github.aca-lab.tianyi.wan22-vace
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/videox-fun)
                ;;
            a100-cu124-wan22-fun)
                required_label=io.github.aca-lab.tianyi.wan22-fun
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/videox-fun:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-wan21-fun-camera)
                required_label=io.github.aca-lab.tianyi.wan21-fun-camera
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/videox-fun)
                ;;
            a100-cu124-wan21-fun|a100-cu124-wan21-fun-flash)
                required_label=io.github.aca-lab.tianyi.wan21-fun
                required_value=1
                packages=/opt/tianyi/videox-fun
                if [[ "$profile" == a100-cu124-wan21-fun-flash ]]; then
                    packages="$packages:/opt/tianyi/flash-attn"
                fi
                runtime_env=(-e PYTHONPATH="$packages")
                ;;
            a100-cu124-videox-fun|a100-cu124-videox-fun-5b)
                required_label=io.github.aca-lab.tianyi.videox-fun
                required_value=1
                packages=/opt/tianyi/videox-fun
                if [[ "$profile" == a100-cu124-videox-fun-5b ]]; then
                    packages="$packages:/opt/tianyi/diffusers039:/opt/tianyi/transformers457:/opt/tianyi/flash-attn"
                fi
                runtime_env=(-e PYTHONPATH="$packages")
                ;;
            a100-cu124-ursa)
                required_label=io.github.aca-lab.tianyi.ursa
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ursa)
                ;;
            a100-cu124-hunyuan-video-fp8)
                required_label=io.github.aca-lab.tianyi.hunyuan-video-fp8
                required_value=1
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH=/opt/tianyi/hunyuan-video-fp8:/opt/tianyi/hunyuan-video:/opt/tianyi/flash-attn
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-hunyuan-video)
                required_label=io.github.aca-lab.tianyi.hunyuan-video
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hunyuan-video:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-skyreels-v1-t2v)
                required_label=io.github.aca-lab.tianyi.skyreels-v1-t2v
                required_value=1
                runtime_env=(--shm-size=32g -e OMP_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e PYTHONPATH=/opt/tianyi/skyreels-v1:/opt/tianyi/skyreels-v1/t2v:/opt/tianyi/skyreels-v1/para/src)
                ;;
            a100-cu124-skyreels-v1-i2v)
                required_label=io.github.aca-lab.tianyi.skyreels-v1-i2v
                required_value=1
                skyreels=/opt/tianyi/skyreels-v1
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e PYTHONPATH="$skyreels:$skyreels/i2v:$skyreels/i2v/diffusers-source/src:$skyreels/i2v/para/src")
                ;;
            a100-cu124-skyreels|a100-cu124-skyreels-flash|a100-cu124-skyreels-df|a100-cu124-skyreels-t2v|a100-cu124-skyreels-i2v-offload|a100-cu124-skyreels-t2v-offload)
                required_label=io.github.aca-lab.tianyi.skyreels
                required_value=1
                skyreels_root="/opt/tianyi/${profile#a100-cu124-}"
                packages="$skyreels_root:/opt/tianyi/skyreels-deps"
                case "$profile" in
                    a100-cu124-skyreels-flash) packages="$packages:/opt/tianyi/flash-attn" ;;
                    a100-cu124-skyreels) ;;
                    *)
                        packages="$packages:/opt/tianyi/skyreels-parallel"
                        runtime_env=(-e OMP_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                        ;;
                esac
                runtime_env+=(-e TIANYI_SKYREELS_ROOT="$skyreels_root" -e PYTHONPATH="$packages")
                ;;
            a100-cu124-boogu-fp8)
                required_label=io.github.aca-lab.tianyi.boogu-fp8
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/boogu-fp8:/opt/tianyi/boogu:/opt/tianyi/transformers457:/opt/tianyi/flash-attn -e device=cpu -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-opencv410)
                required_label=io.github.aca-lab.tianyi.opencv410
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/opencv410)
                ;;
            a100-cu124-boogu)
                required_label=io.github.aca-lab.tianyi.boogu
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/boogu:/opt/tianyi/transformers457:/opt/tianyi/flash-attn -e device=cuda:0 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-ip-adapter-faceid)
                required_label=io.github.aca-lab.tianyi.ip-adapter-faceid
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-ip-adapter)
                required_label=io.github.aca-lab.tianyi.ip-adapter
                required_value=1
                ;;
            a100-cu124-flux2-nf4)
                required_label=io.github.aca-lab.tianyi.bnb0455
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bnb0455:/opt/tianyi/transformers457)
                ;;
            a100-cu124-qwen-nf4)
                required_label=io.github.aca-lab.tianyi.bnb0455
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bnb0455:/opt/tianyi/diffusers039:/opt/tianyi/transformers457)
                ;;
            a100-cu124-lingbot-world-nf4)
                required_label=io.github.aca-lab.tianyi.bnb0455
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bnb0455:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-lingbot-world|a100-cu124-lingbot-world-fast)
                required_label=io.github.aca-lab.tianyi.${profile#a100-cu124-}
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/lingbot-world:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-lingbot-comfy)
                required_label=io.github.aca-lab.tianyi.lingbot-comfy
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/pano-erp:/opt/tianyi/cosmos-predict2
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-lingbot-world-v2-comfy)
                required_label=io.github.aca-lab.tianyi.lingbot-world-v2-comfy
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/flash-attn)
                ;;
            a100-cu124-lingbot-world-v2)
                required_label=io.github.aca-lab.tianyi.lingbot-world-v2
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/lingbot-world-v2:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-midi-3d)
                required_label=io.github.aca-lab.tianyi.midi-3d
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/midi-3d:/opt/tianyi/midi-3d/deps)
                ;;
            a100-cu124-real3d)
                required_label=io.github.aca-lab.tianyi.real3d
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/real3d)
                ;;
            a100-cu124-meshgpt-preview)
                required_label=io.github.aca-lab.tianyi.meshgpt-preview
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/meshgpt-preview)
                ;;
            a100-cu124-nvcomposer)
                required_label=io.github.aca-lab.tianyi.nvcomposer
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/nvcomposer:/opt/tianyi/nvcomposer/deps)
                ;;
            a100-cu124-trellis-cpp)
                required_label=io.github.aca-lab.tianyi.trellis-cpp
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e LD_LIBRARY_PATH=/opt/tianyi/trellis-cpp:/opt/python310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/opt/python310/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib)
                ;;
            a100-cu124-sd-cpp)
                required_label=io.github.aca-lab.tianyi.sd-cpp
                required_value=1
                runtime_env=(-e LD_LIBRARY_PATH=/opt/python310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/opt/python310/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib)
                ;;
            a100-cu124-llama-b4132)
                required_label=io.github.aca-lab.tianyi.llama-b4132
                required_value=1
                runtime_env=(-e LD_LIBRARY_PATH=/opt/tianyi/llama-b4132:/opt/python310/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/opt/python310/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/nvidia/lib64:/usr/local/nvidia/lib
                             -e PYTHONPATH=/opt/tianyi/parquet19)
                ;;
            a100-cu124-commavq)
                required_label=io.github.aca-lab.tianyi.commavq
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/commavq)
                ;;
            a100-cu124-image-reward)
                required_label=io.github.aca-lab.tianyi.image-reward
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/imagereward)
                ;;
            a100-cu124-autoawq|a100-cu124-autoawq-vqa)
                if [[ "$profile" = a100-cu124-autoawq-vqa ]]; then
                    GPU_ID=${GPU_ID:-0,1}
                fi
                required_label=io.github.aca-lab.tianyi.autoawq
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/autoawq:/opt/tianyi/nunchaku-tr4562:/opt/tianyi/lm-eval)
                ;;
            a100-cu124-mmlu-tr451)
                required_label=io.github.aca-lab.tianyi.mmlu
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lm-eval)
                ;;
            a100-cu124-mmlu-tr581)
                required_label=io.github.aca-lab.tianyi.mmlu-t5gemma
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mmlu-t5gemma:/opt/sdxs/lib/python3.10/site-packages:/opt/tianyi/lm-eval)
                ;;
            a100-cu124-mmlu|a100-cu124-mmlu-sharded)
                if [[ "$profile" = a100-cu124-mmlu-sharded ]]; then
                    GPU_ID=${GPU_ID:-0,1,2,3,4}
                fi
                required_label=io.github.aca-lab.tianyi.mmlu
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lm-eval:/opt/tianyi/wan22-torch25)
                ;;
            a100-cu124-parquet19-tr457)
                required_label=io.github.aca-lab.tianyi.parquet19
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers457:/opt/tianyi/parquet19)
                ;;
            a100-cu124-terra)
                required_label=io.github.aca-lab.tianyi.terra-4m
                required_value=1
                bin="/opt/tianyi/vqgan-jax/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/terra-orbax -e XLA_PYTHON_CLIENT_PREALLOCATE=false)
                ;;
            a100-cu124-usgs)
                required_label=io.github.aca-lab.tianyi.terra-4m
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/usgs-terrain -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-vidxtend)
                required_label=io.github.aca-lab.tianyi.vidxtend
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vidxtend/src:/opt/tianyi/vidxtend/deps:/opt/tianyi/skimage025
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-vqgan-jax)
                required_label=io.github.aca-lab.tianyi.vqgan-jax
                required_value=1
                bin="/opt/tianyi/vqgan-jax/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/parquet19 -e XLA_PYTHON_CLIENT_PREALLOCATE=false)
                set -- bash /workspace/tianyi/models/vqgan_imagenet_f16_16384/author_source.sh "$@"
                ;;
            a100-cu124-dalle-jax)
                required_label=io.github.aca-lab.tianyi.dalle-jax
                required_value=1
                bin="/opt/tianyi/vqgan-jax/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dalle-jax -e XLA_PYTHON_CLIENT_PREALLOCATE=false)
                set -- bash /workspace/tianyi/models/vqgan_imagenet_f16_16384/author_source.sh "$@"
                ;;
            a100-cu124-dalle-legacy)
                required_label=io.github.aca-lab.tianyi.dalle-legacy
                required_value=1
                bin="/opt/tianyi/vqgan-jax/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dalle-legacy:/opt/tianyi/diffree -e XLA_PYTHON_CLIENT_PREALLOCATE=false)
                set -- bash /workspace/tianyi/models/flax_dalle_mini/author_source.sh "$@"
                ;;
            a100-cu124-flax-sd)
                required_label=io.github.aca-lab.tianyi.flax-diffusers022
                required_value=1
                bin="/opt/tianyi/vqgan-jax/bin:$bin"
                runtime_env=(-e XLA_PYTHON_CLIENT_PREALLOCATE=false)
                ;;
            a100-cu124-sdxl029)
                required_label=io.github.aca-lab.tianyi.sdxl029
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sdxl029)
                ;;
            a100-cu124-motioncrafter)
                required_label=io.github.aca-lab.tianyi.motioncrafter
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/motioncrafter:/opt/tianyi/skyreels-deps)
                ;;
            a100-cu124-triposf)
                required_label=io.github.aca-lab.tianyi.triposf
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/triposf:/opt/tianyi/flash-attn -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-hunyuan3d-omni)
                required_label=io.github.aca-lab.tianyi.hunyuan3d-omni
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=12g -e PYTHONPATH=/opt/tianyi/hunyuan3d-omni:/opt/tianyi/hy3d-bench/deps:/opt/tianyi/skimage025)
                ;;
            a100-cu124-direct3d-s2)
                required_label=io.github.aca-lab.tianyi.direct3d-s2
                required_value=1
                direct3d_root=/opt/tianyi/direct3d-s2
                runtime_env=(--shm-size=12g -e PYTHONPATH="$direct3d_root:$direct3d_root/deps:/opt/tianyi/skimage025:/opt/tianyi/flash-attn"
                             -e TIANYI_DINOV2_SOURCE="$direct3d_root/dinov2")
                ;;
            a100-cu124-michelangelo)
                required_label=io.github.aca-lab.tianyi.michelangelo
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=12g -e PYTHONPATH=/opt/tianyi/michelangelo:/opt/tianyi/michelangelo/deps:/opt/tianyi/lightning19:/opt/tianyi/skimage025)
                ;;
            a100-cu124-zoedepth)
                required_label=io.github.aca-lab.tianyi.zoedepth
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/zoedepth/zoe -e TIANYI_MIDAS_SOURCE=/opt/tianyi/zoedepth/midas)
                ;;
            a100-cu124-parquet19|a100-cu124-parquet19-cpu)
                required_label=io.github.aca-lab.tianyi.parquet19
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/parquet19)
                if [[ "$profile" == a100-cu124-parquet19-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-musicinfuser)
                required_label=io.github.aca-lab.tianyi.musicinfuser
                required_value=1
                music=/opt/tianyi/musicinfuser
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$music:$music/mochi/src:$music/deps:/opt/tianyi/mochi-native:/opt/tianyi/transformers-4.56:/opt/tianyi/skyreels-deps:/opt/tianyi/flash-attn")
                ;;
            a100-cu124-mochi-native)
                required_label=io.github.aca-lab.tianyi.mochi-native
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/mochi-native/src:/opt/tianyi/mochi-native:/opt/tianyi/transformers-4.56:/opt/tianyi/skyreels-deps)
                ;;
            a100-cu124-mochi-nf4)
                required_label=io.github.aca-lab.tianyi.bnb0455
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bnb0455:/opt/tianyi/diffusers038:/opt/tianyi/transformers457)
                ;;
            a100-cu124-vibe)
                required_label=io.github.aca-lab.tianyi.vibe
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vibe:/opt/tianyi/transformers457)
                ;;
            a100-cu124-qwen-quanto)
                required_label=io.github.aca-lab.tianyi.skyreels
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers038:/opt/tianyi/transformers457:/opt/tianyi/skyreels-parallel)
                ;;
            a100-cu124-twinflow-qwen|a100-cu124-twinflow-z)
                required_label=io.github.aca-lab.tianyi.twinflow
                required_value=1
                twinflow_path=/opt/tianyi/twinflow:/opt/tianyi/twinflow/src
                if [ "$profile" = a100-cu124-twinflow-qwen ]; then
                    twinflow_path=$twinflow_path:/opt/tianyi/diffusers038:/opt/tianyi/transformers457
                fi
                runtime_env=(-e PYTHONPATH="$twinflow_path")
                ;;
            a100-cu124-diffusers035-tr457)
                required_label=io.github.aca-lab.tianyi.diffusers035
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers035:/opt/tianyi/transformers457)
                ;;
            a100-cu124-kiwi-edit)
                required_label=io.github.aca-lab.tianyi.wan22-a14b
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers457:/opt/tianyi/wan22-torch25
                             -e TOKENIZERS_PARALLELISM=false -e FORCE_QWENVL_VIDEO_READER=torchvision)
                ;;
            a100-cu124-hypermotion)
                required_label=io.github.aca-lab.tianyi.cogvideox039
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/transformers457:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-diffusers036-tr457)
                required_label=io.github.aca-lab.tianyi.cogvideox039
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers457)
                ;;
            a100-cu124-prunavaed)
                required_label=io.github.aca-lab.tianyi.prunavaed
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/prunavaed:/opt/tianyi/diffusers038)
                ;;
            a100-cu124-diffusers038-tr581)
                required_label=io.github.aca-lab.tianyi.diffusers038
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers038)
                ;;
            a100-cu124-diffusers038-tr457)
                required_label=io.github.aca-lab.tianyi.diffusers038
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers038:/opt/tianyi/transformers457)
                ;;
            a100-cu124-diffusers038)
                required_label=io.github.aca-lab.tianyi.diffusers038
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers038)
                ;;
            a100-cu124-ort1192)
                required_label=io.github.aca-lab.tianyi.ort1192
                required_value=1
                bin=/opt/tianyi/ort1192/bin
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ort1192 -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-arm-nss)
                required_label=io.github.aca-lab.tianyi.arm-nss
                required_value=1
                runtime_env=(--shm-size=2g -e PYTHONPATH=/opt/tianyi/arm-nss)
                ;;
            a100-cu124-windowseat)
                required_label=io.github.aca-lab.tianyi.windowseat
                required_value=1
                GPU_ID=${GPU_ID:-0,1}
                runtime_env=(--shm-size=2g -e PYTHONPATH=/opt/tianyi/windowseat:/opt/tianyi/diffusers039:/opt/tianyi/transformers457)
                ;;
            a100-cu124-stream-diffvsr)
                required_label=io.github.aca-lab.tianyi.stream-diffvsr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stream-diffvsr)
                ;;
            a100-cu124-swiftvr)
                required_label=io.github.aca-lab.tianyi.swiftvr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/swiftvr)
                ;;
            a100-cu124-sd-image-conditioned)
                required_label=io.github.aca-lab.tianyi.sd-image-conditioned
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sd-image-conditioned:/opt/tianyi/lightning19:/opt/tianyi/kolors-inpaint -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-diffree)
                required_label=io.github.aca-lab.tianyi.diffree
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffree:/opt/tianyi/diffree/stable_diffusion:/opt/tianyi/lightning19:/opt/tianyi/kolors-inpaint)
                ;;
            a100-cu124-actionmesh)
                required_label=io.github.aca-lab.tianyi.actionmesh
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                actionmesh=/opt/tianyi/actionmesh
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$actionmesh:$actionmesh/deps:/opt/tianyi/triposg:/opt/tianyi/triposg/deps:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/skimage025")
                ;;
            a100-cu124-triplanegaussian)
                required_label=io.github.aca-lab.tianyi.triplanegaussian
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                triplanegaussian=/opt/tianyi/triplanegaussian
                runtime_env=(--shm-size=8g -e OMP_NUM_THREADS=4 -e U2NET_HOME=/root/.cache/torch/u2net
                    -e PYTHONPATH="$triplanegaussian:$triplanegaussian/deps:$triplanegaussian/point-e:/opt/tianyi/u2net")
                ;;
            a100-cu124-hunyuan3d1)
                required_label=io.github.aca-lab.tianyi.hunyuan3d1
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=8g -e OMP_NUM_THREADS=4 -e U2NET_HOME=/root/.cache/torch/u2net
                    -e PYTHONPATH=/opt/tianyi/hunyuan3d1:/opt/tianyi/u2net)
                ;;
            a100-cu124-instantmesh)
                required_label=io.github.aca-lab.tianyi.instantmesh
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e OMP_NUM_THREADS=4 -e PYTHONPATH=/opt/tianyi/instantmesh)
                ;;
            a100-cu124-triposr)
                required_label=io.github.aca-lab.tianyi.triposr
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/triposr)
                ;;
            a100-cu124-ort1202|a100-cu124-triposr-ios)
                required_label=io.github.aca-lab.tianyi.ort1202
                required_value=1
                if [[ "$profile" == a100-cu124-triposr-ios ]]; then
                    bin="/opt/3dtopia-env/bin:$bin"
                fi
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ort1202 -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-diffusers036-tr456|a100-cu124-eurosat)
                if [[ "$profile" = a100-cu124-eurosat ]]; then
                    GPU_ID=${GPU_ID:-0,1,2,3,4}
                fi
                required_label=io.github.aca-lab.tianyi.diffusers037
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers-4.56)
                ;;
            a100-cu124-glm-image)
                required_label=io.github.aca-lab.tianyi.glm-image
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/transformers500:/opt/tianyi/diffusers037)
                ;;
            a100-cu124-klein-style-transfer)
                required_label=io.github.aca-lab.tianyi.mapanything
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56)
                ;;
            a100-cu124-diffusers037-tr456)
                required_label=io.github.aca-lab.tianyi.diffusers037
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers037:/opt/tianyi/transformers-4.56)
                ;;
            a100-cu124-diffusers037)
                required_label=io.github.aca-lab.tianyi.diffusers037
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers037)
                ;;
            a100-cu124-refcontrol-depth)
                required_label=io.github.aca-lab.tianyi.refcontrol-depth
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/controlnet-aux/src:/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56)
                ;;
            a100-cu124-cogvideox-canny)
                required_label=io.github.aca-lab.tianyi.cogvideox-canny
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cogvideox-canny)
                ;;
            a100-cu124-cogvideox039|a100-cu124-diffusers039-tr457)
                required_label=io.github.aca-lab.tianyi.cogvideox039
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers457)
                ;;
            a100-cu124-svd040)
                required_label=io.github.aca-lab.tianyi.cogvideox040
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers040)
                ;;
            a100-cu124-cogvideox040)
                required_label=io.github.aca-lab.tianyi.cogvideox040
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers040:/opt/tianyi/transformers457)
                ;;
            a100-cu124-pidinet)
                required_label=io.github.aca-lab.tianyi.pidinet
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pidinet)
                ;;
            a100-cu124-hi3d)
                required_label=io.github.aca-lab.tianyi.hi3d
                required_value=1
                bin="/opt/lhm-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hi3d:/opt/tianyi/hi3d/deps:/opt/tianyi/xformers-029p2:/opt/tianyi/lightning19:/opt/tianyi/kolors-inpaint:/opt/tianyi/u2net:/opt/tianyi/dfloat11/python
                    -e U2NET_HOME=/root/.cache/torch/u2net -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-stable-zero123)
                required_label=io.github.aca-lab.tianyi.stable-zero123
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stable-zero123:/opt/tianyi/lightning19:/opt/tianyi/kolors-inpaint:/opt/tianyi/u2net)
                ;;
            a100-cu124-zero123)
                required_label=io.github.aca-lab.tianyi.zero123
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/zero123:/opt/tianyi/lightning19:/opt/tianyi/kolors-inpaint:/opt/tianyi/u2net)
                ;;
            a100-cu124-sharp)
                required_label=io.github.aca-lab.tianyi.apple-sharp
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                sharp=/opt/tianyi/apple-sharp
                runtime_env=(-e PYTHONPATH="$sharp:$sharp/src:$sharp/deps")
                ;;
            a100-cu124-brickgpt)
                required_label=io.github.aca-lab.tianyi.brickgpt
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/brickgpt/src:/opt/tianyi/parquet19)
                ;;
            a100-cu124-lamp)
                required_label=io.github.aca-lab.tianyi.nunchaku-qwen
                required_value=1
                runtime_env=(-e OMP_NUM_THREADS=8 -e PYTHONPATH=/opt/tianyi/nunchaku-tr4562)
                ;;
            a100-cu124-nunchaku-qwen036)
                required_label=io.github.aca-lab.tianyi.nunchaku-qwen
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku:/opt/tianyi/nunchaku-tr4562)
                ;;
            a100-cu124-nunchaku-qwen037)
                required_label=io.github.aca-lab.tianyi.nunchaku-qwen
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku:/opt/tianyi/diffusers037)
                ;;
            a100-cu124-nunchaku-z)
                required_label=io.github.aca-lab.tianyi.nunchaku-z
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku-z:/opt/tianyi/nunchaku)
                ;;
            a100-cu124-nunchaku031)
                required_label=io.github.aca-lab.tianyi.nunchaku031
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku031)
                ;;
            a100-cu124-nunchaku|a100-cu124-nunchaku039)
                required_label=io.github.aca-lab.tianyi.nunchaku
                required_value=1
                if [ "$profile" = a100-cu124-nunchaku039 ]; then
                    bin="/opt/sdxs/bin:$bin"
                    runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku:/opt/tianyi/diffusers039)
                else
                    runtime_env=(-e PYTHONPATH=/opt/tianyi/nunchaku)
                fi
                ;;
            a100-cu124-controlnet-tile)
                required_label=io.github.aca-lab.tianyi.controlnet-tile
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/controlnet-tile:/opt/tianyi/xformers-029p2)
                ;;
            a100-cu124-xformers029p2)
                required_label=io.github.aca-lab.tianyi.xformers029p2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/xformers-029p2)
                ;;
            a100-cu124-storymaker)
                required_label=io.github.aca-lab.tianyi.storymaker
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/storymaker:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages)
                ;;
            a100-cu124-hunyuanportrait|a100-cu124-hunyuanportrait-cpu)
                required_label=io.github.aca-lab.tianyi.hunyuanportrait
                required_value=1
                portrait=/opt/tianyi/hunyuanportrait
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH="$portrait:$portrait/deps:/opt/tianyi/ort1202:/opt/tianyi/skyreels-deps"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-anidoc)
                required_label=io.github.aca-lab.tianyi.anidoc
                required_value=1
                anidoc=/opt/tianyi/anidoc
                runtime_env=(-e TIANYI_ANIDOC_SOURCE="$anidoc"
                             -e PYTHONPATH="$anidoc:$anidoc/deps:/opt/tianyi/vidxtend/deps:/opt/tianyi/hunyuanportrait/deps"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-consisid-preview)
                required_label=io.github.aca-lab.tianyi.consisid-preview
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/consisid-preview:/opt/tianyi/ort1192-py310:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-mtvcraft|a100-cu124-mtvcraft-audio)
                required_label=io.github.aca-lab.tianyi.mtvcraft
                required_value=1
                mtv=/opt/tianyi/mtvcraft
                runtime_env=(--shm-size=16g -e TIANYI_MTVCRAFT_SOURCE="$mtv"
                             -e PYTHONPATH="/workspace:$mtv/mtv:$mtv/deps:/opt/tianyi/humo/env/lib/python3.10/site-packages"
                             -e TORCH_CUDA_ARCH_LIST=8.0)
                if [[ "$profile" == *-audio ]]; then
                    bin="/opt/tianyi/ffmpeg44/bin:$bin"
                    use_gpu=false
                fi
                ;;
            a100-cu124-skyreels-a1|a100-cu124-skyreels-a1-score)
                required_label=io.github.aca-lab.tianyi.skyreels-a1
                required_value=1
                sky=/opt/tianyi/skyreels-a1
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$sky:$sky/deps:/opt/tianyi/facexlib:/opt/tianyi/mediapipe-face:/opt/ecomid/lib/python3.10/site-packages"
                             -e PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python)
                if [[ "$profile" == *-score ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-magicmotion)
                required_label=io.github.aca-lab.tianyi.magicmotion
                required_value=1
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                             -e PYTHONPATH=/opt/tianyi/magicmotion)
                ;;
            a100-cu124-sonic|a100-cu124-sonic-prepare|a100-cu124-sonic-score)
                required_label=io.github.aca-lab.tianyi.sonic
                required_value=1
                sonic=/opt/tianyi/sonic
                case "$profile" in
                    *-prepare)
                        use_gpu=false
                        runtime_env=(-e PYTHONPATH="$sonic/deps")
                        ;;
                    *-score)
                        runtime_env=(-e PYTHONPATH="$sonic/score:/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps")
                        ;;
                    *)
                        runtime_env=(--shm-size=8g -e PYTHONPATH="$sonic/deps:/opt/tianyi/meigen-multitalk/deps")
                        ;;
                esac
                ;;
            a100-cu124-longcat-avatar)
                required_label=io.github.aca-lab.tianyi.longcat-avatar
                required_value=1
                GPU_ID=${GPU_ID:-0,1,2,3}
                avatar=/opt/tianyi/longcat-avatar
                runtime_env=(--shm-size=16g -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 -e TORCH_NCCL_BLOCKING_WAIT=1
                             -e PYTHONPATH="$avatar/deps:/opt/tianyi/longcat-video/deps:/opt/tianyi/flash-attn")
                ;;
            a100-cu124-v-express|a100-cu124-v-express-cpu)
                [[ "$profile" != *-cpu ]] || use_gpu=false
                required_label=io.github.aca-lab.tianyi.v-express
                required_value=1
                runtime_env=(--shm-size=8g -e PYTHONPATH=/opt/tianyi/v-express/deps)
                case "$1" in python|python3) shift; set -- /usr/bin/python3 "$@" ;; esac
                ;;
            a100-cu124-meigen-multitalk)
                required_label=io.github.aca-lab.tianyi.meigen-multitalk
                required_value=1
                multitalk=/opt/tianyi/meigen-multitalk
                runtime_env=(--shm-size=16g -e PYTHONPATH="$multitalk:$multitalk/deps:/opt/tianyi/flash-attn")
                ;;
            a100-cu124-sama)
                required_label=io.github.aca-lab.tianyi.sama
                required_value=1
                sama=/opt/tianyi/sama
                runtime_env=(--shm-size=16g -e TORCH_COMPILE_DISABLE=1 -e OMP_NUM_THREADS=8
                             -e PYTHONPATH="$sama:$sama/deps:/opt/tianyi/transformers-4.56:/opt/tianyi/wan22-torch25")
                ;;
            a100-cu124-sama-score)
                required_label=io.github.aca-lab.tianyi.wan22-a14b
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan22-torch25)
                ;;
            a100-cu124-ditto)
                required_label=io.github.aca-lab.tianyi.ditto
                required_value=1
                runtime_env=(--shm-size=8g -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                             -e PYTHONPATH=/opt/tianyi/ditto:/opt/tianyi/sama/deps:/opt/tianyi/pandas:/opt/tianyi/diffusers039:/opt/tianyi/transformers457)
                ;;
            a100-cu124-game-editing)
                required_label=io.github.aca-lab.tianyi.game-editing
                required_value=1
                game=/opt/tianyi/game-editing
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$game:$game/examples/wanvideo/model_inference:/opt/tianyi/cosmos-predict2:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/flash-attn"
                             -e DIFFSYNTH_SKIP_DOWNLOAD=true)
                ;;
            a100-cu124-scail-preview)
                required_label=io.github.aca-lab.tianyi.scail-preview
                required_value=1
                scail=/opt/tianyi/scail-preview
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(--shm-size=16g
                             -e PYTHONPATH="$scail:$scail/deps:/opt/tianyi/flash-attn"
                             -e SCAIL_LOW_MEMORY_CHECKPOINT_LOAD=1
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-scail2-sat)
                required_label=io.github.aca-lab.tianyi.scail2-sat
                required_value=1
                scail=/opt/tianyi/scail2-sat
                runtime_env=(--shm-size=32g
                             -e PYTHONPATH="$scail:$scail/deps:/opt/tianyi/transformers457:/opt/tianyi/mtvcraft/deps:/opt/tianyi/flash-attn"
                             -e SCAIL2_COMPONENT_OFFLOAD=1 -e SCAIL2_SLICE_FULL_CHECKPOINT=1
                             -e SCAIL2_INFERENCE_NO_TRAINING_IMPORT=1
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-lucidfusion|a100-cu124-lucidfusion-cpu)
                required_label=io.github.aca-lab.tianyi.lucidfusion
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lucidfusion:/opt/tianyi/lucidfusion/deps:/opt/tianyi/opencv410
                             -e OMP_NUM_THREADS=4)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-spatialgen)
                required_label=io.github.aca-lab.tianyi.spatialgen
                required_value=1
                runtime_env=(--shm-size=12g
                             -e PYTHONPATH=/opt/tianyi/spatialgen:/opt/tianyi/spatialgen/deps:/opt/tianyi/xformers-029p2:/opt/tianyi/diffusers039
                             -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-kdtalker)
                required_label=io.github.aca-lab.tianyi.kdtalker
                required_value=1
                kdtalker=/opt/tianyi/kdtalker
                runtime_env=(-e TIANYI_KDTALKER_SOURCE="$kdtalker/upstream"
                             -e PYTHONPATH="$kdtalker/deps:/opt/tianyi/hunyuanportrait/deps:/opt/tianyi/liveportrait/deps:/opt/tianyi/ort1192-py310:/opt/tianyi/humo/env/lib/python3.10/site-packages"
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-lvd)
                required_label=io.github.aca-lab.tianyi.lvd
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lvd -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-pytorch-fid)
                required_label=io.github.aca-lab.tianyi.huggingnft
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/huggingnft
                             -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-stable-velocity)
                required_label=io.github.aca-lab.tianyi.stable-velocity
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/stable-velocity/StableVM:/opt/tianyi/huggingnft
                             -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-imm)
                required_label=io.github.aca-lab.tianyi.imm
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/imm:/opt/tianyi/huggingnft
                             -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                ;;
            a100-cu124-digit)
                required_label=io.github.aca-lab.tianyi.digit
                required_value=1
                runtime_env=(--shm-size=24g -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
                             -e PYTHONPATH=/opt/tianyi/digit:/opt/tianyi/digit/deps:/opt/tianyi/lightning19)
                ;;
            a100-cu124-voxtell|a100-cu124-voxtell-cpu)
                required_label=io.github.aca-lab.tianyi.voxtell
                required_value=1
                runtime_env=(--shm-size=12g -e PYTHONPATH=/opt/tianyi/voxtell/deps:/opt/tianyi/transformers457:/opt/tianyi/nv-generate/deps
                             -e OMP_NUM_THREADS=8)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-anysplat|a100-cu124-anysplat-cpu)
                required_label=io.github.aca-lab.tianyi.anysplat
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/anysplat:/opt/tianyi/apple-sharp/deps:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/pixelsplat/env/lib/python3.10/site-packages)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-sail-recon)
                required_label=io.github.aca-lab.tianyi.sail-recon
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sail-recon)
                ;;
            a100-cu124-zipmo|a100-cu124-zipmo-cpu)
                required_label=io.github.aca-lab.tianyi.zipmo
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/zipmo:/opt/tianyi/zipmo/deps)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-up2you|a100-cu124-up2you-cpu)
                required_label=io.github.aca-lab.tianyi.up2you
                required_value=1
                bin=/opt/3dtopia-env/bin
                runtime_env=(-e PYTHONPATH=/opt/tianyi/up2you:/opt/tianyi/up2you/deps:/opt/tianyi/lgm/deps:/opt/tianyi/triplanegaussian/deps
                             -e TIANYI_DINOV2_SOURCE=/opt/tianyi/up2you/dinov2)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-nv-generate)
                required_label=io.github.aca-lab.tianyi.nv-generate
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/nv-generate:/opt/tianyi/nv-generate/deps:/opt/tianyi/nv-generate/radimagenet
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-granite-wxc|a100-cu124-granite-wxc-cpu)
                required_label=io.github.aca-lab.tianyi.granite-wxc
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/granite-wxc:/opt/tianyi/granite-wxc/deps:/opt/tianyi/wan22-torch25
                             -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-meshanything|a100-cu124-meshanything-cpu)
                required_label=io.github.aca-lab.tianyi.meshanything
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/meshanything:/opt/tianyi/meshanythingv2/deps:/opt/tianyi/flash-attn)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-meshanythingv2|a100-cu124-meshanythingv2-cpu)
                required_label=io.github.aca-lab.tianyi.meshanythingv2
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/meshanythingv2:/opt/tianyi/meshanythingv2/deps:/opt/tianyi/flash-attn)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-motionpro)
                required_label=io.github.aca-lab.tianyi.motionpro
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/motionpro:/opt/tianyi/motionpro/deps:/opt/tianyi/motionpro/tools/co-tracker
                             -e MPLBACKEND=Agg -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4)
                ;;
            a100-cu124-imontage)
                required_label=io.github.aca-lab.tianyi.imontage
                required_value=1
                bin="/opt/python310/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/imontage:/opt/tianyi/imontage/deps:/opt/tianyi/flash-attn:/opt/tianyi/skyreels-deps)
                ;;
            a100-cu124-matrix-game)
                required_label=io.github.aca-lab.tianyi.matrix-game
                required_value=1
                bin="/opt/python310/bin:$bin"
                runtime_env=(--shm-size=32g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e OMP_NUM_THREADS=8
                             -e PYTHONPATH=/opt/tianyi/matrix-game:/opt/tianyi/matrix-game/deps:/opt/tianyi/wan22-torch25:/opt/tianyi/skyreels-parallel)
                ;;
            a100-cu124-matrix-game-3)
                required_label=io.github.aca-lab.tianyi.matrix-game-3
                required_value=1
                runtime_env=(--shm-size=32g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
                             -e OMP_NUM_THREADS=8
                             -e PYTHONPATH=/opt/tianyi/matrix-game-3/Matrix-Game-3:/opt/tianyi/matrix-game-3/deps:/opt/tianyi/hunyuan-video15/deps)
                ;;
            a100-cu124-rose)
                required_label=io.github.aca-lab.tianyi.rose
                required_value=1
                bin="/opt/python310/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/rose:/opt/tianyi/flash-attn:/opt/tianyi/apple-sharp/deps)
                ;;
            a100-cu124-wan-move)
                required_label=io.github.aca-lab.tianyi.wan-move
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/wan-move:/opt/tianyi/flash-attn:/opt/tianyi/skyreels-deps)
                ;;
            a100-cu124-kolors-ip-adapter)
                required_label=io.github.aca-lab.tianyi.kolors-inpaint
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kolors-inpaint:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-kolors-faceid)
                required_label=io.github.aca-lab.tianyi.kolors-inpaint
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kolors-inpaint:/opt/tianyi/diffusers039:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages)
                ;;
            a100-cu124-kolors-inpaint)
                required_label=io.github.aca-lab.tianyi.kolors-inpaint
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kolors-inpaint)
                ;;
            a100-cu124-flextools)
                required_label=io.github.aca-lab.tianyi.flextools
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-diffusers0371-flash)
                required_label=io.github.aca-lab.tianyi.pano-erp
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pano-erp:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-diffusers0371|a100-cu124-pano-erp)
                required_label=io.github.aca-lab.tianyi.pano-erp
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pano-erp)
                ;;
            a100-cu124-pyramid-flow)
                required_label=io.github.aca-lab.tianyi.pyramid-flow
                required_value=1
                bin="/opt/pyramid-flow/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pyramid-flow)
                ;;
            a100-cu124-anyflow040|a100-cu124-anyflow038|a100-cu124-anyflow038-tr450)
                required_label=io.github.aca-lab.tianyi.anyflow
                required_value=1
                case "$profile" in
                    a100-cu124-anyflow038-tr450) anyflow_path=/opt/tianyi/anyflow038:/opt/tianyi/diffusers038:/opt/tianyi/anyflow450 ;;
                    a100-cu124-anyflow038) anyflow_path=/opt/tianyi/anyflow038:/opt/tianyi/diffusers038; bin="/opt/sdxs/bin:$bin" ;;
                    a100-cu124-anyflow040) anyflow_path=/opt/tianyi/anyflow:/opt/tianyi/diffusers040; bin="/opt/sdxs/bin:$bin" ;;
                esac
                runtime_env=(-e PYTHONPATH="$anyflow_path")
                ;;
            a100-cu124-diffusers040-tr581-gguf)
                required_label=io.github.aca-lab.tianyi.diffusers-gguf
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers040:/opt/tianyi/gguf)
                ;;
            a100-cu124-diffusers040-tr581)
                required_label=io.github.aca-lab.tianyi.cogvideox040
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers040)
                ;;
            a100-cu124-lakonlab)
                required_label=io.github.aca-lab.tianyi.lakonlab
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lakonlab:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-krea2-ostris-039)
                required_label=io.github.aca-lab.tianyi.krea2-outfit
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039)
                ;;
            a100-cu124-krea2-outfit)
                required_label=io.github.aca-lab.tianyi.krea2-outfit
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                ;;
            a100-cu124-fashn-vton)
                required_label=io.github.aca-lab.tianyi.fashn-vton
                required_value=1
                bin="/opt/tianyi/fashn-vton/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fashn-vton/src)
                ;;
            a100-cu124-krea2-edit)
                required_label=io.github.aca-lab.tianyi.krea2-edit
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/krea2-edit/outpaint:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-krea2-diffsynth)
                required_label=io.github.aca-lab.tianyi.krea2-diffsynth
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/krea2-diffsynth:/opt/tianyi/krea2-diffsynth/deps:/opt/tianyi/mmlu-t5gemma)
                ;;
            a100-cu124-diffusers039-tr581)
                required_label=io.github.aca-lab.tianyi.cogvideox039
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039)
                ;;
            a100-cu124-wala)
                required_label=io.github.aca-lab.tianyi.wala
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=16g -e WALA_DINO_SOURCE=/opt/tianyi/mapanything/dinov2
                    -e XFORMERS_DISABLED=1
                    -e PYTHONPATH=/opt/tianyi/wala:/opt/tianyi/wala/deps:/opt/tianyi/trellis-text/deps)
                ;;
            a100-cu124-charactergen)
                required_label=io.github.aca-lab.tianyi.charactergen
                required_value=1
                bin="/opt/tianyi/character-gen/bin:/opt/tianyi/character-gen/geometry/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/character-gen/3D_Stage:/opt/3dtopia-env/lib/python3.10/site-packages
                    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-meshcoder)
                required_label=io.github.aca-lab.tianyi.meshcoder
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/meshcoder/src:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/xformers-029p2
                    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-physx-anything|a100-cu124-physx-omni)
                required_label="io.github.aca-lab.tianyi.${profile#a100-cu124-}"
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=12g -e SPCONV_ALGO=native -e SPARSE_BACKEND=spconv
                    -e ATTN_BACKEND=flash_attn -e XFORMERS_DISABLED=1
                    -e PYTHONPATH="/opt/tianyi/${profile#a100-cu124-}":/opt/tianyi/physx-deps:/opt/tianyi/trellis-text/deps:/opt/tianyi/flash-attn:/opt/tianyi/u2net)
                ;;
            a100-cu124-trellis-text|a100-cu124-trellis-image)
                required_label="io.github.aca-lab.tianyi.${profile#a100-cu124-}"
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                runtime_env=(--shm-size=12g -e ATTN_BACKEND=flash_attn -e SPARSE_BACKEND=spconv
                    -e TRELLIS_DINO_SOURCE=/opt/tianyi/mapanything/dinov2 -e XFORMERS_DISABLED=1
                    -e PYTHONPATH=/opt/tianyi/trellis-text:/opt/tianyi/trellis-text/deps:/opt/tianyi/trellis2/deps:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-openai-clip)
                required_label=io.github.aca-lab.tianyi.openai-clip
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/openai-clip)
                ;;
            a100-cu124-omnidreams)
                required_label=io.github.aca-lab.tianyi.omnidreams
                required_value=1
                bin=/opt/omnidreams/bin:/usr/local/cuda-12.8/bin
                flashdreams=/opt/tianyi/flashdreams
                runtime_env=(--shm-size=8g -e CUDA_HOME=/usr/local/cuda-12.8
                             -e LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs
                             -e MAX_JOBS=4
                             -e PYTHONPATH="$flashdreams/flashdreams:$flashdreams/integrations_v2:$flashdreams/integrations_v2/omnidreams/impl/ludus-renderer")
                ;;
            a100-cu124-anylight-prep)
                required_label=io.github.aca-lab.tianyi.anylight-prep
                required_value=1
                bin="/opt/blender-5.2.5:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56
                             -e LD_LIBRARY_PATH=/opt/tianyi/blender-vulkan/usr/lib/x86_64-linux-gnu)
                ;;
            a100-cu124-diffusers039-tr456)
                required_label=io.github.aca-lab.tianyi.diffusers039
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56)
                ;;
            a100-cu124-icedit-moe)
                required_label=io.github.aca-lab.tianyi.icedit-moe
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/icedit/icedit)
                ;;
            a100-cu124-umo)
                required_label=io.github.aca-lab.tianyi.umo
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/umo:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-qwen-edit-causal)
                required_label=io.github.aca-lab.tianyi.qwen-edit-causal
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/qwen-edit-causal:/opt/tianyi/diffusers038:/opt/tianyi/transformers457)
                ;;
            a100-cu124-deepgen-edit)
                required_label=io.github.aca-lab.tianyi.deepgen-edit
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/deepgen)
                ;;
            a100-cu124-vincie)
                required_label=io.github.aca-lab.tianyi.vincie
                required_value=1
                bin="/opt/tianyi/vincie/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vincie:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-joyai-image)
                required_label=io.github.aca-lab.tianyi.joyai-image
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/joyai-image:/opt/tianyi/joyai-image/src:/opt/tianyi/transformers457:/opt/tianyi/flash-attn
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-instructir)
                required_label=io.github.aca-lab.tianyi.instructir
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/instructir)
                ;;
            a100-cu124-alimama-flux)
                required_label=io.github.aca-lab.tianyi.alimama-flux
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/flux-inpaint0302)
                ;;
            a100-cu124-sd35-ipa)
                required_label=io.github.aca-lab.tianyi.sd35-ipa
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sd35-ipa)
                ;;
            a100-cu124-hdm-xut)
                required_label=io.github.aca-lab.tianyi.hdm-xut
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/hdm-xut/src)
                ;;
            a100-cu124-omniconsistency)
                required_label=io.github.aca-lab.tianyi.omniconsistency
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/omniconsistency:/opt/tianyi/omniconsistency/deps)
                ;;
            a100-cu124-omnigen|a100-cu124-libreflux)
                required_label=io.github.aca-lab.tianyi.omnigen
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/omnigen:/opt/tianyi/phymotion-env)
                ;;
            a100-cu124-yahoo-background)
                required_label=io.github.aca-lab.tianyi.yahoo-background
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/yahoo-background:/opt/tianyi/kolors-inpaint:/opt/tianyi/pixart-caption)
                ;;
            a100-cu124-motiondirector)
                required_label=io.github.aca-lab.tianyi.motiondirector
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/motiondirector:/opt/tianyi/diffusers039)
                ;;
            a100-cu124-genfocus)
                required_label=io.github.aca-lab.tianyi.genfocus
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/genfocus)
                ;;
            a100-cu124-lumipic)
                required_label=io.github.aca-lab.tianyi.lumipic
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/lumipic:/opt/tianyi/diffusers039 -e OPENCV_IO_ENABLE_OPENEXR=1)
                ;;
            a100-cu124-sdnq)
                required_label=io.github.aca-lab.tianyi.sdnq
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sdnq)
                ;;
            a100-cu124-diffusers039-skimage)
                required_label=io.github.aca-lab.tianyi.portrait-sr
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/skimage025)
                ;;
            a100-cu124-diffusers039)
                required_label=io.github.aca-lab.tianyi.diffusers039
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039)
                ;;
            a100-cu124-pixart-caption)
                required_label=io.github.aca-lab.tianyi.pixart-caption
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/pixart-caption)
                ;;
            a100-cu124-nucleus)
                required_label=io.github.aca-lab.tianyi.nucleus
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kontext041)
                ;;
            a100-cu124-ultraflux)
                required_label=io.github.aca-lab.tianyi.ultraflux
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ultraflux:/opt/tianyi/kontext041)
                ;;
            a100-cu124-kontext041)
                required_label=io.github.aca-lab.tianyi.kontext041
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kontext041)
                ;;
            a100-cu124-ideogram4)
                required_label=io.github.aca-lab.tianyi.ideogram4
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ideogram4/src)
                ;;
            a100-cu124-ideogram4-nf4)
                required_label=io.github.aca-lab.tianyi.ideogram4
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ideogram4/src:/opt/tianyi/mmlu-t5gemma)
                ;;
            a100-cu124-bonsai-mlx)
                required_label=io.github.aca-lab.tianyi.bonsai-mlx
                required_value=1
                bin=/opt/bonsai-mlx/bin
                nvidia=/opt/bonsai-mlx/lib/python3.11/site-packages/nvidia
                bonsai=/opt/tianyi/bonsai-native
                cuda_dir=/opt/tianyi/cuda-12.4-runtime
                runtime_env=(-e CUDA_HOME="$cuda_dir"
                             -e MLX_CUDA_USE_CUDNN_SDPA=0
                             -e PYTHONPATH="$bonsai/mflux/src:$bonsai/studio"
                             -e LD_LIBRARY_PATH="$nvidia/cudnn/lib:$nvidia/nccl/lib:$cuda_dir/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64")
                ;;
            a100-cu124-bonsai)
                required_label=io.github.aca-lab.tianyi.bonsai
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bonsai:/opt/tianyi/pano-erp:/opt/tianyi/mmlu-t5gemma)
                ;;
            a100-cu124-qwen-layered)
                required_label=io.github.aca-lab.tianyi.mmlu-t5gemma
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/diffusers039:/opt/tianyi/mmlu-t5gemma:/opt/tianyi/gguf:/opt/tianyi/skimage025)
                ;;
            a100-cu124-uno)
                required_label=io.github.aca-lab.tianyi.uno
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/uno:/opt/tianyi/diffusers039 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-uso)
                required_label=io.github.aca-lab.tianyi.uso
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/uso:/opt/tianyi/diffusers039 -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-sdxs)
                required_label=io.github.aca-lab.tianyi.sdxs
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                ;;
            a100-cu124-medical-sr)
                required_label=io.github.aca-lab.tianyi.medical-sr
                required_value=1
                bin="/opt/lhm-env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/medical-sr)
                ;;
            a100-cu124-lhm)
                required_label=io.github.aca-lab.tianyi.lhm
                required_value=1
                bin="/opt/lhm-env/bin:$bin"
                lhm_source=/root/.cache/huggingface/tianyi/lhm/LHM
                runtime_env=(-e LHM_SOURCE="$lhm_source" -e LHM_GFPGAN_WEIGHTS="$lhm_source/gfpgan/weights"
                             -e PYTHONPATH="$lhm_source/.tianyi-python:$lhm_source:$lhm_source/engine/pose_estimation:/workspace")
                ;;
            a100-cu124-3dtopia)
                required_label=io.github.aca-lab.tianyi.3dtopia-xl
                required_value=1
                bin="/opt/3dtopia-env/bin:$bin"
                ;;
            a100-cu124-spandrel041)
                required_label=io.github.aca-lab.tianyi.spandrel041
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/spandrel041:/opt/tianyi/comfy0185:/opt/tianyi/comfy0185/deps)
                ;;
            a100-cu124-vidtome)
                required_label=io.github.aca-lab.tianyi.vidtome
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/vidtome)
                ;;
            a100-cu124-wan21-vae)
                required_label=io.github.aca-lab.tianyi.davis-jpeg
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/ComfyUI -e OMP_NUM_THREADS=4)
                ;;
            a100-cu124-seedvr2-1p4b)
                required_label=io.github.aca-lab.tianyi.seedvr2-1p4b
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-wan21-wrapper)
                required_label=io.github.aca-lab.tianyi.wan21-wrapper
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e TIANYI_COMFY_ROOT=/opt/tianyi/wan21-wrapper -e OMP_NUM_THREADS=1)
                ;;
            a100-cu124-bindweave)
                required_label=io.github.aca-lab.tianyi.bindweave
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e NVIDIA_TF32_OVERRIDE=0)
                ;;
            a100-cu124-comfy0185)
                required_label=io.github.aca-lab.tianyi.comfy0185
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e TIANYI_COMFY_ROOT=/opt/tianyi/comfy0185 -e PYTHONPATH=/opt/tianyi/comfy0185/deps)
                ;;
            a100-cu124-xflux-realism)
                required_label=io.github.aca-lab.tianyi.xflux-realism
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/xflux-realism)
                ;;
            a100-cu124-xflux)
                required_label=io.github.aca-lab.tianyi.xflux
                required_value=2
                runtime_env=(-e PYTHONPATH=/opt/tianyi/xflux -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-fastgan)
                required_label=io.github.aca-lab.tianyi.fastgan
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/fastgan)
                ;;
            a100-cu124-projected-gan)
                required_label=io.github.aca-lab.tianyi.projected-gan
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/projected-gan)
                ;;
            a100-cu124-energy-matching)
                required_label=io.github.aca-lab.tianyi.energy-matching
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/energy-matching)
                ;;
            a100-cu124-hairfastgan|a100-cu124-hairfastgan-cpu)
                if [[ "$profile" == *-cpu ]]; then use_gpu=false; fi
                required_label=io.github.aca-lab.tianyi.hairfastgan
                required_value=1
                hairfast=/opt/tianyi/hairfastgan
                runtime_env=(-e PYTHONPATH="$hairfast:$hairfast/extensions:$hairfast/deps:$hairfast/openai-clip:/opt/tianyi/kdtalker/deps:/opt/tianyi/huggingnft")
                ;;
            a100-cu124-huggingnft)
                required_label=io.github.aca-lab.tianyi.huggingnft
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/huggingnft:/opt/tianyi/kolors-inpaint)
                ;;
            a100-cu124-coco-caption)
                required_label=io.github.aca-lab.tianyi.coco-caption
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/coco-caption)
                ;;
            a100-cu124-ecomid)
                required_label=io.github.aca-lab.tianyi.ecomid
                required_value=1
                bin="/opt/ecomid/bin:$bin"
                ;;
            a100-cu124-kontext-tryon)
                required_label=io.github.aca-lab.tianyi.kontext-tryon
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/kontext-tryon:/opt/tianyi/ort1202:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-davis-pose)
                required_label=io.github.aca-lab.tianyi.davis-pose
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/davis-pose:/opt/tianyi/davis-pose/deps:/opt/tianyi/skimage025
                             -e AUX_ORT_PROVIDERS=CPUExecutionProvider -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-depthcrafter)
                required_label=io.github.aca-lab.tianyi.depthcrafter
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/depthcrafter:/opt/tianyi/depthcrafter/deps)
                ;;
            a100-cu124-restyle-prep)
                required_label=io.github.aca-lab.tianyi.ffmpeg44-minterpolate
                required_value=1
                use_gpu=false
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/parquet19:/opt/tianyi/gdown)
                ;;
            a100-cu124-ltx23-deblur)
                required_label=io.github.aca-lab.tianyi.ffmpeg44-zscale
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:/opt/comfy/bin:$bin"
                ;;
            a100-cu124-davis-colorizer)
                required_label=io.github.aca-lab.tianyi.ffmpeg44-aac
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:/opt/comfy/bin:$bin"
                ;;
            a100-cu124-davis-restoration)
                required_label=io.github.aca-lab.tianyi.davis-restoration
                required_value=2
                bin="/opt/tianyi/ffmpeg44/bin:/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/skimage025:/opt/tianyi/diffbir-v1/python -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-hy-motion)
                required_label=io.github.aca-lab.tianyi.hy-motion
                required_value=1
                bin="/opt/sdxs/bin:$bin"
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/hy-motion:/opt/tianyi/hy-motion/deps:/opt/tianyi/mmlu-t5gemma
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                set -- bash -c 'cd /opt/tianyi/hy-motion && exec "$@"' bash "$@"
                ;;
            a100-cu124-hy-motion-eval)
                required_label=io.github.aca-lab.tianyi.hy-motion
                required_value=1
                bin="/opt/tianyi/hy-render/bin:/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/workspace:/opt/tianyi/hy-motion/deps -e HY_MOTION_ROOT=/opt/tianyi/hy-motion -e NODE_PATH=/opt/tianyi/hy-render/node_modules
                             -e PLAYWRIGHT_BROWSERS_PATH=/opt/tianyi/hy-render/browsers -e FORCE_QWENVL_VIDEO_READER=decord)
                ;;
            a100-cu124-ltx098)
                required_label=io.github.aca-lab.tianyi.ltx098
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/comfy-ltx098:/opt/tianyi/comfy-ltx098/deps)
                ;;
            a100-cu124-klein-9b-erp)
                required_label=io.github.aca-lab.tianyi.klein-9b-erp
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/erp-projection)
                ;;
            a100-cu124-ltx-lcs)
                required_label=io.github.aca-lab.tianyi.flux2-lcs
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-panelpainter)
                required_label=io.github.aca-lab.tianyi.panelpainter
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-one-to-all|a100-cu124-one-to-all-cpu)
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                required_label=io.github.aca-lab.tianyi.one-to-all
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:/opt/tianyi/ort1202:/opt/tianyi/davis-pose/deps
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                if [[ "$profile" == *-cpu ]]; then
                    use_gpu=false
                fi
                ;;
            a100-cu124-ltx-iced-insight)
                required_label=io.github.aca-lab.tianyi.ltx-iced-insight
                required_value=1
                bin="/opt/tianyi/ffmpeg44/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/ltx-iced-insight:/opt/tianyi/transformers457:/opt/tianyi/nava/deps)
                ;;
            a100-cu124-ltx-layerstyle)
                required_label=io.github.aca-lab.tianyi.layerstyle-geometry
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-xflux-stsb)
                required_label=io.github.aca-lab.tianyi.xflux-stsb
                required_value=1
                bin="/opt/comfy/bin:$bin"
                use_gpu=false
                runtime_env=(--cpus=16 -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16
                             -e OPENBLAS_NUM_THREADS=16 -e PYTHONPATH=/opt/tianyi/xflux-stsb)
                ;;
            a100-cu124-pig-encoder)
                required_label=io.github.aca-lab.tianyi.parquet19
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/ComfyUI:/opt/tianyi/calcuis-nodes:/opt/tianyi/parquet19)
                ;;
            a100-cu124-ltx-edit-plugins)
                required_label=io.github.aca-lab.tianyi.comfy-edit-plugins
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-ltx-distilled-gguf)
                required_label=io.github.aca-lab.tianyi.ltx-distilled-gguf
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/comfy-ltx098/deps)
                ;;
            a100-cu124-ltx097-controls)
                required_label=io.github.aca-lab.tianyi.ltx097-controls
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-ltx097-dev)
                required_label=io.github.aca-lab.tianyi.ltx097-dev
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-ltx-gguf-ffmpeg44)
                required_label=io.github.aca-lab.tianyi.gguf-ffmpeg44
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-int8-fast)
                required_label=io.github.aca-lab.tianyi.int8-fast
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-wan22-int8-w8a8)
                required_label=io.github.aca-lab.tianyi.wan22-int8-w8a8
                required_value=1
                bin="/opt/comfy/bin:$bin"
                if [[ -n "${TIANYI_WAN_INT8_SOURCE:-}" ]]; then
                    rclone_config=${RCLONE_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/rclone/rclone.conf}
                    runtime_env=(-e TIANYI_WAN_INT8_SOURCE -e RCLONE_CONFIG=/run/tianyi/rclone.conf
                                 --mount "type=bind,src=$rclone_config,dst=/run/tianyi/rclone.conf,readonly")
                fi
                ;;
            a100-cu124-sulphur-i2v)
                required_label=io.github.aca-lab.tianyi.sulphur-i2v
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/sulphur-i2v/python)
                ;;
            a100-cu124-bernini-mlx)
                required_label=io.github.aca-lab.tianyi.bernini-mlx
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bernini-mlx:/opt/tianyi/bernini-renderer/renderer:/opt/tianyi/bernini-renderer/veomni:/opt/tianyi/bernini-renderer/deps:/opt/tianyi/transformers457:/opt/tianyi/flash-attn
                    -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-bernini-renderer)
                required_label=io.github.aca-lab.tianyi.bernini-renderer
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bernini-renderer/renderer:/opt/tianyi/bernini-renderer/veomni:/opt/tianyi/bernini-renderer/deps:/opt/tianyi/transformers457:/opt/tianyi/flash-attn
                    -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-bernini-t2i)
                required_label=io.github.aca-lab.tianyi.bernini-t2i
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/bernini-renderer/renderer:/opt/tianyi/bernini-renderer/veomni:/opt/tianyi/bernini-renderer/deps:/opt/tianyi/hidream-o1:/opt/tianyi/transformers457:/opt/tianyi/flash-attn
                    -e OMP_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-bernini-r)
                required_label=io.github.aca-lab.tianyi.bernini-r
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-finegrain-placement)
                required_label=io.github.aca-lab.tianyi.finegrain-placement
                required_value=1
                bin="/opt/tianyi/turbodiffusion/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/finegrain-placement:/opt/tianyi/diffusers039:/opt/tianyi/transformers-4.56
                             -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-magicquill)
                required_label=io.github.aca-lab.tianyi.magicquill
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/magicquill)
                ;;
            a100-cu124-shotstream)
                required_label=io.github.aca-lab.tianyi.shotstream
                required_value=1
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/shotstream:/opt/tianyi/shotstream/deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-infiniteyou)
                required_label=io.github.aca-lab.tianyi.infiniteyou
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/infiniteyou:/opt/tianyi/infiniteyou/deps:/opt/tianyi/ort1192-py310:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-arc2face)
                required_label=io.github.aca-lab.tianyi.arc2face
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/arc2face:/opt/tianyi/arc2face/deps:/opt/tianyi/ort1192-py310:/opt/ecomid/lib/python3.10/site-packages
                             -e LD_LIBRARY_PATH=/opt/tianyi/ort1202/cuda-libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
                ;;
            a100-cu124-dra-ctrl)
                required_label=io.github.aca-lab.tianyi.dra-ctrl
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/dra-ctrl:/opt/tianyi/dra-ctrl/deps:/opt/tianyi/flash-attn
                             -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-spatialedit)
                GPU_ID=${GPU_ID:-0,1}
                required_label=io.github.aca-lab.tianyi.spatialedit
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/spatialedit:/opt/tianyi/spatialedit/deps:/opt/tianyi/transformers457
                             -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-qwen2vl-flux)
                required_label=io.github.aca-lab.tianyi.qwen2vl-flux
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/qwen2vl-flux:/opt/tianyi/qwen2vl-flux/deps
                             -e OMP_NUM_THREADS=8 -e TORCH_COMPILE_DISABLE=1)
                ;;
            a100-cu124-latentsync|a100-cu124-latentsync-cpu|a100-cu124-latentsync-legacy)
                required_label=io.github.aca-lab.tianyi.latentsync
                required_value=2
                latentsync_root=/opt/tianyi/latentsync
                runtime=current
                if [ "$profile" = a100-cu124-latentsync-legacy ]; then
                    runtime=legacy
                    bin=/usr/bin
                elif [ "$profile" = a100-cu124-latentsync-cpu ]; then
                    use_gpu=false
                fi
                runtime_env=(-e PYTHONPATH="$latentsync_root/$runtime:$latentsync_root:$latentsync_root/$runtime/deps"
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
                ;;
            a100-cu124-syncnet)
                required_label=io.github.aca-lab.tianyi.syncnet
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/syncnet:/opt/tianyi/syncnet/deps)
                ;;
            a100-cu124-syncnet-cpu)
                use_gpu=false
                required_label=io.github.aca-lab.tianyi.flashhead
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/syncnet:/opt/tianyi/syncnet-cpu:/opt/tianyi/syncnet/deps
                             -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2)
                ;;
            a100-cu124-bernini-r-s2v)
                required_label=io.github.aca-lab.tianyi.bernini-r-s2v
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(--shm-size=16g -e OMP_NUM_THREADS=8)
                ;;
            a100-cu124-stepvideo-t2v|a100-cu124-stepvideo-ti2v)
                stepvideo=${profile#a100-cu124-}
                required_label=io.github.aca-lab.tianyi.$stepvideo
                required_value=1
                GPU_ID=${GPU_ID:-0,1,2,3}
                runtime_env=(--shm-size=32g -e PYTHONPATH="/opt/tianyi/$stepvideo:/opt/tianyi/stepvideo-t2v/deps:/opt/tianyi/one-to-all/deps"
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OMP_NUM_THREADS=8
                             -e TOKENIZERS_PARALLELISM=false)
                ;;
            a100-cu124-cogvideo-sat)
                required_label=io.github.aca-lab.tianyi.cogvideo-sat
                required_value=1
                runtime_env=(--shm-size=32g -e PYTHONPATH=/opt/tianyi/cogvideo-sat/sat:/opt/tianyi/cogvideo-sat/deps:/opt/tianyi/mtvcraft/deps
                             -e CUDA_HOME=/usr/local/cuda-12.4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-joyai-echo)
                required_label=io.github.aca-lab.tianyi.joyai-echo
                required_value=1
                runtime_env=(-e PYTHONPATH=/opt/tianyi/joyai-echo:/opt/tianyi/transformers457:/opt/tianyi/nava/deps)
                ;;
            a100-cu124-joyai-echo-gguf|a100-cu124-joyai-echo-surgical)
                required_label=io.github.aca-lab.tianyi.${profile#a100-cu124-}
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/transformers457
                             -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8)
                ;;
            a100-cu124-ltx-gguf)
                required_label=io.github.aca-lab.tianyi.gguf
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-fashion-tb)
                required_label=io.github.aca-lab.tianyi.fashion-tb
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-ltx-workflows)
                required_label=io.github.aca-lab.tianyi.ltx-workflows
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-portrait-sr)
                required_label=io.github.aca-lab.tianyi.portrait-sr
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/skimage025)
                ;;
            a100-cu124-sulphur-q4)
                required_label=io.github.aca-lab.tianyi.sulphur-q4
                required_value=1
                runtime_env=(-e TIANYI_COMFY_ROOT=/opt/tianyi/sulphur-q4/ComfyUI)
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-turbowan13)
                required_label=io.github.aca-lab.tianyi.turbowan13
                required_value=1
                bin="/opt/tianyi/turbowan13/env/bin:$bin"
                runtime_env=(-e CUDA_LAUNCH_BLOCKING=1 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
                    -e PYTHONPATH=/opt/tianyi/turbowan13/source/turbodiffusion:/opt/tianyi/turbowan13:/opt/tianyi/turbodiffusion/src/turbodiffusion:/opt/tianyi/flash-attn)
                ;;
            a100-cu124-turbodiffusion)
                required_label=io.github.aca-lab.tianyi.turbodiffusion
                required_value=1
                bin="/opt/tianyi/turbodiffusion/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/turbodiffusion/src:/opt/tianyi/turbodiffusion/src/turbodiffusion)
                ;;
            a100-cu124-cinemo)
                required_label=io.github.aca-lab.tianyi.cinemo
                required_value=1
                bin="/opt/tianyi/cinemo/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/cinemo:/opt/tianyi/cinemo/pipelines:/opt/tianyi/cinemo/models)
                ;;
            a100-cu124-voyager)
                required_label=io.github.aca-lab.tianyi.voyager
                required_value=1
                bin="/opt/tianyi/hunyuan-video-i2v/env/bin:$bin"
                runtime_env=(--shm-size=16g -e PYTHONPATH=/opt/tianyi/voyager:/opt/tianyi/voyager/deps:/opt/tianyi/flash-attn
                             -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-hunyuan-i2v)
                required_label=io.github.aca-lab.tianyi.hunyuan-i2v
                required_value=1
                bin="/opt/tianyi/hunyuan-video-i2v/env/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/tianyi/flash-attn -e MODEL_BASE=ckpts -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
                ;;
            a100-cu124-wan21-vae)
                required_label=io.github.aca-lab.tianyi.ltx-workflows
                required_value=1
                bin="/opt/comfy/bin:$bin"
                runtime_env=(-e PYTHONPATH=/opt/ComfyUI)
                ;;
            a100-cu124-ltx-best-face-id)
                required_label=io.github.aca-lab.tianyi.ltx-best-face-id
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-wavedit|a100-cu124-wavedit-prepare|a100-cu124-wavedit-metric)
                if [[ "$profile" == *-prepare ]]; then use_gpu=false; fi
                required_label=io.github.aca-lab.tianyi.wavedit
                required_value=1
                wavedit=/opt/tianyi/wavedit
                runtime_env=(-e PYTHONPATH="$wavedit:$wavedit/deps:$wavedit/medicalnet"
                             -e ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4)
                ;;
            a100-cu124-bfs-head-swap)
                required_label=io.github.aca-lab.tianyi.rmbg
                required_value=1
                bin="/opt/comfy/bin:$bin"
                ;;
            a100-cu124-ltx) bin="/opt/comfy/bin:$bin" ;;
            a100-cu124-flash-attn|a100-cu124-imgedit-eval) runtime_env=(-e PYTHONPATH=/opt/tianyi/flash-attn) ;;
            *) required_label= ;;
        esac
        if [[ -n "$required_label" ]]; then
            runtime_env+=(-e PATH="$bin:$system_path")
            profile=a100-cu124
        fi
        ;;
esac
image="tianyi:$profile"
# Older local images can be reused by the profiles they already support.
installed=$(docker image inspect -f "{{ with .Config.Labels }}{{ index . \"$required_label\" }}{{ end }}" "$image" 2>/dev/null || echo missing)
if [[ "$installed" == missing || ( -n "$required_label" && "$installed" != "$required_value" ) ]]; then
    docker build -f "$root/dockerfiles/Dockerfile_${profile//-/_}" -t "$image" "$root/dockerfiles" >&2
fi
if $build_only; then
    exit 0
fi

output_dir=${TIANYI_OUTPUT_DIR:-$root/outputs}

# Docker parses --gpus as CSV. Quote its device field so 0,1 remains one list.
gpu_args=()
if $use_gpu; then
    gpu_args=(--gpus "\"device=${GPU_ID:-0}\"")
fi
network_args=()
if [[ -n "${TIANYI_DOCKER_NETWORK:-}" ]]; then
    network_args=(--network "$TIANYI_DOCKER_NETWORK")
fi
# Pass through host proxy settings for public checkpoint and dataset downloads.
for name in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
    if [[ -v "$name" ]]; then
        runtime_env+=(-e "$name")
    fi
done

exec docker run --rm "${gpu_args[@]}" "${network_args[@]}" \
    "${runtime_env[@]}" -e HF_TOKEN -e HF_ENDPOINT -e HF_HUB_OFFLINE \
    -v "$root:/workspace" -w /workspace \
    -v "$output_dir:/outputs" -v "$output_dir:/workspace/outputs" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    -v "${TORCH_HOME:-$HOME/.cache/torch}:/root/.cache/torch" \
    "$image" "$@"
