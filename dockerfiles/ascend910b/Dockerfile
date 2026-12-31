FROM ubuntu:22.04 AS ffmpeg44
COPY build-ffmpeg44.sh /tmp/build-ffmpeg44.sh
RUN bash /tmp/build-ffmpeg44.sh

FROM node:20.19.5-bullseye-slim AS hymotion_renderer
RUN npm install --prefix /opt/hy-render --omit=dev playwright@1.56.1 three@0.160.0 \
    && PLAYWRIGHT_BROWSERS_PATH=/opt/hy-render/browsers /opt/hy-render/node_modules/.bin/playwright install chromium --no-shell \
    && mkdir -p /opt/hy-render/bin && cp /usr/local/bin/node /opt/hy-render/bin/node

FROM python:3.10.20-slim-bookworm AS philox
RUN apt-get update && apt-get install -y --no-install-recommends g++
COPY ascend910b/philox.cpp /tmp/philox.cpp
RUN g++ -std=c++17 -shared -fPIC -O3 -fopenmp -ffp-contract=off /tmp/philox.cpp -o /tmp/philox.so
RUN python -m pip install --no-cache-dir Cython==0.29.37 setuptools==79.0.1 wheel==0.45.1 \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation \
        --target /opt/tianyi/rudalle youtokentome==1.0.6

# Only the CPU sparse marching cubes binding is needed from cuBVH.
COPY model-sources.env /tmp/model-sources.env
RUN . /tmp/model-sources.env \
    && python -m pip install --no-cache-dir pybind11==3.0.1 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ashawkey/cubvh/tar.gz/$CUBVH_REVISION', '/tmp/cubvh.tgz')" \
    && mkdir /tmp/cubvh && cd /tmp/cubvh \
    && tar xzf /tmp/cubvh.tgz --strip-components=1 --wildcards '*/include/cpu' '*/LICENSE' \
    && printf '%s\n' '#include <pybind11/numpy.h>' '#include "spmc.h"' 'namespace py = pybind11;' > spmc.cpp \
    && sed -n '/^static .* sparse_marching_cubes_cpu(/,/^}/p' include/cpu/api_cpu.h >> spmc.cpp \
    && echo 'PYBIND11_MODULE(_spmc, m) { m.def("mc", &sparse_marching_cubes_cpu); }' >> spmc.cpp \
    && g++ -O3 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) -Iinclude/cpu spmc.cpp -o /tmp/_spmc.so

FROM philox AS wbench_corr
COPY ascend910b/wbench-correlation.cpp /tmp/
RUN g++ -O3 -march=native -std=c++17 -fPIC -shared -fopenmp /tmp/wbench-correlation.cpp -o /tmp/correlation.so

FROM philox AS ursa_noise
COPY ascend910b/ursa-exponential.cpp /tmp/
RUN g++ -O3 -std=c++17 -fPIC -shared -fopenmp -mavx512f -mavx512dq \
    /tmp/ursa-exponential.cpp -o /tmp/ursa-exponential.so

FROM philox AS lgm_raster
COPY ascend910b/lgm_blend.cpp /tmp/
RUN g++ -O3 -std=c++17 -fPIC -shared -fopenmp /tmp/lgm_blend.cpp -o /tmp/blend.so

FROM philox AS spatialgen_raster
ARG PYTORCH3D_REVISION=ddfc55127fed1a74514cd24db08a7c2e62e76b08
COPY ascend910b/spatialgen.cpp /tmp/
RUN cd /tmp \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/$PYTORCH3D_REVISION', 'pytorch3d.tgz')" \
    && tar xzf pytorch3d.tgz --strip-components=1 "pytorch3d-$PYTORCH3D_REVISION/pytorch3d" "pytorch3d-$PYTORCH3D_REVISION/LICENSE" \
    && g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC spatialgen.cpp -o pytorch3d/points.so \
    && mv LICENSE pytorch3d/ && rm -r pytorch3d/csrc

FROM philox AS asset_harvester_raster
COPY ascend910b/asset-harvester.cpp /tmp/
RUN g++ -std=c++17 -O3 -ffp-contract=fast -march=native -fopenmp -shared -fPIC /tmp/asset-harvester.cpp -o /tmp/raster.so

FROM philox AS sharp_raster
COPY ascend910b/sharp.cpp /tmp/
RUN g++ -std=c++17 -O3 -fopenmp -shared -fPIC /tmp/sharp.cpp -o /tmp/composite.so

FROM philox AS imm_noise
ARG SFU_SIM_REVISION=42926e7c95e210e21b2a5a624368d60b24cbabfa
COPY ascend910b/imm_normal.cpp /tmp/imm_normal.cpp
RUN mkdir /tmp/sfu && cd /tmp/sfu \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/hzX40000000/SFU-Sim/tar.gz/$SFU_SIM_REVISION', 'sfu.tgz')" \
    && echo 'f2f90fc0b0b0ea1861d9898e02e21965ccfc0f795e18a26375dafbdddf4c32b1  sfu.tgz' | sha256sum -c - \
    && tar xzf sfu.tgz --strip-components=1 \
    && g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off $(python -m pybind11 --includes) -I. -Iinclude \
        /tmp/imm_normal.cpp -Llib -lmufu_model -o /tmp/_imm_normal.so

FROM philox AS surfa
ARG SURFA_REVISION=ca4e26317d3556776268ede7de20752743bf49a2
RUN python -m pip install --no-cache-dir numpy==1.26.4 Cython==3.1.4 \
    && python -m pip install --no-cache-dir --no-build-isolation --no-deps --target /opt/surfa \
        "https://codeload.github.com/freesurfer/surfa/tar.gz/$SURFA_REVISION#sha256=6cf111ffa360726c26ae63b3948ab6a9d2bd4ae6e47a549f941cdd997e0ceae8"

FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.10 AS llama_cann
ARG LLAMA_VISION_REVISION=836d57176dc699a726c55418e4f96b8ca628e1bf
COPY ascend910b/llama-cann.patch /tmp/
RUN python3 -m pip install --no-cache-dir cmake==3.31.6 ninja==1.11.1.4 \
    && mkdir -p /tmp/llama /opt/tianyi/llama-vision \
    && curl -fsSL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA_VISION_REVISION" -o /tmp/llama.tar.gz \
    && echo 'af433e4cfa960c3f257c9cba972a95e69108306368301e35da7be3df5383fb05  /tmp/llama.tar.gz' | sha256sum -c - \
    && tar xzf /tmp/llama.tar.gz -C /tmp/llama --strip-components=1 \
    && patch --fuzz=0 -d /tmp/llama -p1 < /tmp/llama-cann.patch
RUN . /usr/local/Ascend/ascend-toolkit/set_env.sh \
    && cmake -S /tmp/llama -B /tmp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CANN=ON -DCANN_INSTALL_DIR=/usr/local/Ascend/cann-9.1.0 -DSOC_TYPE=Ascend910B2 -DUSE_ACL_GRAPH=OFF \
        -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_COMMIT=836d571 \
    && LIBRARY_PATH=/usr/local/Ascend/cann-9.1.0/lib64:$LIBRARY_PATH cmake --build /tmp/build --target llama-mtmd-cli -j 6 \
    && cp /tmp/build/bin/llama-mtmd-cli /tmp/llama/LICENSE /opt/tianyi/llama-vision/

FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.10 AS trellis_cann
ARG TRELLIS_CPP_REVISION=c0bed38c1578f7e36e3e50c8ff1e38fa0d47583f
ARG TRELLIS_CPP_GGML_REVISION=f8697b33795db2ee6a2569b40853ca6aaa69f9b9
RUN python3 -m pip install --no-cache-dir cmake==3.31.6 \
    && mkdir -p /tmp/trellis/thirdparty/ggml \
    && curl -fsSL --retry 3 "https://codeload.github.com/pwilkin/trellis.cpp/tar.gz/$TRELLIS_CPP_REVISION" -o /tmp/trellis.tgz \
    && curl -fsSL --retry 3 "https://codeload.github.com/pwilkin/ggml/tar.gz/$TRELLIS_CPP_GGML_REVISION" -o /tmp/ggml.tgz \
    && echo '84a3654d2b3bbf775e632ce22e482310ff9b050c9b87325bd78802a9d2239bd3  /tmp/trellis.tgz' | sha256sum -c - \
    && echo '09cbe1f78182715549d23189ea29bc9b5f5bd55e0d4bc1d9fdbde26a67e1f04c  /tmp/ggml.tgz' | sha256sum -c - \
    && tar xzf /tmp/trellis.tgz -C /tmp/trellis --strip-components=1 \
    && tar xzf /tmp/ggml.tgz -C /tmp/trellis/thirdparty/ggml --strip-components=1
COPY ascend910b/trellis-cpp.patch /tmp/
RUN . /usr/local/Ascend/ascend-toolkit/set_env.sh \
    && patch --fuzz=0 -d /tmp/trellis -p1 < /tmp/trellis-cpp.patch \
    && cmake -S /tmp/trellis -B /tmp/build -DCMAKE_BUILD_TYPE=Release \
        -DSOC_TYPE=Ascend910B -DGGML_CANN=ON -DGGML_CUDA=OFF -DTRELLIS_WEBP=OFF \
        -DTRELLIS_RETOPO_MATCHING=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TESTS=OFF \
        -DGGML_BUILD_SERVER=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    && LIBRARY_PATH=/usr/local/Ascend/cann-9.1.0/lib64:$LIBRARY_PATH cmake --build /tmp/build --target trellis-cli -j 4 \
    && dst=/opt/tianyi/trellis-cpp && mkdir -p "$dst" \
    && cp -a /tmp/build/trellis-cli /tmp/build/libggml*.so* /tmp/trellis/LICENSE "$dst/" \
    && cp /tmp/trellis/thirdparty/ggml/LICENSE "$dst/LICENSE.ggml"


FROM python:3.10.20-slim-bookworm AS ascend_packages

ENV HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 libfribidi0 \
    && rm -rf /var/lib/apt/lists/*

# torchvision 0.27.1 requests torch 2.12.1. Keep the torch build paired with torch-npu.
RUN python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu \
        torch==2.12.0+cpu torchvision==0.27.1+cpu
RUN python -m pip install --no-cache-dir torch-npu==2.12.0 diffusers==0.38.0 \
        transformers==4.57.1 accelerate==1.10.1 huggingface-hub==0.36.2 safetensors==0.8.0 \
        pillow==11.3.0 numpy==2.2.6 scipy==1.15.3 scikit-image==0.25.2 \
        attrs decorator protobuf cloudpickle ml-dtypes \
    && python -m pip install --no-cache-dir --no-deps clean-fid==0.1.35

# Load the same Lightweight GAN as A100 without importing the training dataset.
ARG HUGGINGNFT_REV=c70a36e07fc95f04b873860eca8f758274933f0e
RUN python -m pip install --no-cache-dir --no-deps pyarrow==18.1.0 pytorch-fid==0.3.0 \
        einops==0.8.2 kornia==0.7.4 kornia-rs==0.1.14 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/AlekseyKorshuk/huggingnft/tar.gz/$HUGGINGNFT_REV', '/tmp/huggingnft.tar.gz')" \
    && mkdir -p /opt/huggingnft \
    && tar -xzf /tmp/huggingnft.tar.gz -C /opt/huggingnft --strip-components=1 \
        "huggingnft-$HUGGINGNFT_REV/huggingnft" "huggingnft-$HUGGINGNFT_REV/LICENSE" \
    && sed -i '/^from datasets import load_dataset$/d; /dataset = load_dataset/i\        from datasets import load_dataset' \
        /opt/huggingnft/huggingnft/lightweight_gan/lightweight_gan.py \
    && rm /tmp/huggingnft.tar.gz
ENV PYTHONPATH=/opt/huggingnft OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

# SD 1.5 single-file loading uses the original Diffusers and Transformers versions.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/sd15 \
        diffusers==0.30.2 transformers==4.51.3 tokenizers==0.21.4 numpy==1.26.4 \
        opencv-python-headless==4.11.0.86 controlnet-aux==0.0.10 \
        omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
    && printf '%s\n' '__version__ = "0.0.10"' > /opt/sd15/controlnet_aux/__init__.py

# NormalBae uses the 0.0.3 detector API and its bundled EfficientNet encoder.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/normalbae controlnet-aux==0.0.3 \
    && printf '%s\n' '__version__ = "0.0.3"' > /opt/normalbae/controlnet_aux/__init__.py

RUN python -m pip install --no-cache-dir --no-deps --target /opt/sd1 diffusers==0.36.0 segmoe==0.0.4
RUN python -m pip install --no-cache-dir --no-deps --target /opt/cpu26 --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchvision==0.21.0+cpu
RUN python -m pip install --no-cache-dir lmdb==1.6.2
COPY --from=philox /tmp/philox.so /opt/philox.so

# The original SD 1.4 checkpoint stores a Lightning ModelCheckpoint callback.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/lightning19 \
        pytorch-lightning==1.9.5 lightning-utilities==0.15.2 torchmetrics==0.6.0 setuptools==79.0.1

# Match the A100 OpenCV encoder used to verify the portrait crops.
RUN python -m pip install --no-cache-dir --no-deps opencv-python-headless==4.10.0.84
RUN python -m pip install --no-cache-dir --no-deps --target /opt/parquet19 pyarrow==19.0.1

ARG FASTGAN_SOURCE_REVISION=1215d6bb570f1e96962f24cb50f1398a62e12ff7
RUN package=/opt/fastgan/huggan_fastgan \
    && mkdir -p "$package" \
    && source="https://huggingface.co/huggan/fastgan-few-shot-anime-face/resolve/$FASTGAN_SOURCE_REVISION" \
    && for file in models.py layers.py utils.py; do \
        python -c "from urllib.request import urlretrieve; urlretrieve('$source/$file', '$package/$file')" || exit 1; done \
    && sed -i -e 's/^from utils import /from .utils import /' \
              -e 's/^from layers import /from .layers import /' \
              -e 's/^from huggan.pytorch.huggan_mixin import HugGANModelHubMixin$/from huggingface_hub import PyTorchModelHubMixin as HugGANModelHubMixin/' \
              "$package/models.py" \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=/opt/fastgan python -c "from huggan_fastgan.models import Generator"

RUN python -m pip install --no-cache-dir --no-deps --target /opt/flux \
        accelerate==1.15.0 peft==0.21.0 sentencepiece==0.2.1

RUN python -m pip install --no-cache-dir --no-deps --target /opt/watermark \
        invisible-watermark==0.2.0 PyWavelets==1.6.0

RUN python -m pip install --no-cache-dir --no-deps --target /opt/sdxl030 \
        accelerate==1.0.1 diffusers==0.30.3 huggingface-hub==0.26.2 \
        peft==0.13.2 tokenizers==0.20.3 transformers==4.46.3

RUN python -m pip install --no-cache-dir --no-deps qwen-vl-utils==0.0.14 \
    && python -m pip install --no-cache-dir --no-deps --target /opt/klein \
        diffusers==0.39.0 transformers==4.56.0 peft==0.21.0
RUN python -m pip install --no-cache-dir --no-deps --target /opt/klein037 diffusers==0.37.1

COPY diffusers040-hub-cache.patch /tmp/
RUN apt-get update && apt-get install -y --no-install-recommends patch \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --no-deps --target /opt/kleinkv \
        diffusers==0.40.0 peft==0.21.0 transformers==4.51.3 tokenizers==0.21.4 \
    && patch -d /opt/kleinkv -p1 < /tmp/diffusers040-hub-cache.patch \
    && rm /tmp/diffusers040-hub-cache.patch
RUN python -m pip install --no-cache-dir --no-deps --target /opt/klein039 \
        diffusers==0.39.0 peft==0.21.0
RUN python -m pip install --no-cache-dir --no-deps --target /opt/klein0370 diffusers==0.37.0
RUN python -m pip install --no-cache-dir --no-deps --target /opt/peft017 peft==0.17.1

RUN python -m pip install --no-cache-dir --no-deps --target /opt/comfy \
        comfy-kitchen==0.2.37 comfy-aimdo==0.5.6 gguf==0.13.0 kornia==0.8.2 kornia-rs==0.2.0 \
        sentencepiece==0.2.2 spandrel==0.4.2 simpleeval==1.0.3 \
    && python -m pip install --no-cache-dir aiohttp==3.14.5 pydantic-settings==2.15.0
ARG COMFY_REV=93810483a4739a1588236919a3128d3070244146
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/$COMFY_REV', '/tmp/comfy.tar.gz')" \
    && echo 'dee45967288962430ea987a9d9b3c184825ff080785e549e0d9ea51c13e651af  /tmp/comfy.tar.gz' | sha256sum -c - \
    && mkdir /opt/ComfyUI && tar xzf /tmp/comfy.tar.gz -C /opt/ComfyUI --strip-components=1 \
    && rm /tmp/comfy.tar.gz
RUN python -m pip install --no-cache-dir --no-deps torchsde==0.2.6 trampoline==0.1.2 av==17.1.0

RUN python -m pip install --no-cache-dir gdown==5.2.0 omegaconf==2.3.0 PyMCubes==0.1.6 trimesh==4.4.9
COPY openlrm-inference.patch ascend910b/openlrm.patch /tmp/
ARG OPENLRM_REV=3108b6902d27912e1dcdce76970eab51436f5b21
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/3DTopia/OpenLRM/tar.gz/$OPENLRM_REV', '/tmp/lrm.tar.gz')" \
    && echo '18806d8465f0f9b1d8284d49a68acd769fdee6c18a77b3ac14532422035cff6c  /tmp/lrm.tar.gz' | sha256sum -c - \
    && mkdir /opt/OpenLRM && tar xzf /tmp/lrm.tar.gz -C /opt/OpenLRM --strip-components=1 \
    && patch -d /opt/OpenLRM -p1 < /tmp/openlrm-inference.patch \
    && patch -d /opt/OpenLRM -p1 < /tmp/openlrm.patch \
    && rm /tmp/lrm.tar.gz /tmp/openlrm*.patch

RUN python -m pip install --no-cache-dir --no-deps spandrel==0.4.1 onnx==1.23.2
RUN python -m pip install --no-cache-dir onnxruntime==1.23.0

ARG AIM_REVISION=ea0ca619b030936478d1c9474a4b5b70a590804a
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/hp-l33/AiM/tar.gz/$AIM_REVISION', '/tmp/aim.tgz')" \
    && echo '02f3aa737260a92ef80936be96aa127c5274e7d7951502ba1e3cb4eb0d331b12  /tmp/aim.tgz' | sha256sum -c - \
    && mkdir /opt/aim && tar xzf /tmp/aim.tgz -C /opt/aim --strip-components=1 \
        --wildcards '*/models/stage1/vq_model.py' '*/LICENSE' \
    && rm /tmp/aim.tgz

ARG COMFY_018_REV=7782171a272bca4bfb8586a5bb801c5c04b5ee6a
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/$COMFY_018_REV', '/tmp/comfy.tar.gz')" \
    && echo '0ab9180469c2e97790e38ff63a97fadf7bdf1d560c6c1c97ea4c4322fcd103cc  /tmp/comfy.tar.gz' | sha256sum -c - \
    && mkdir /opt/comfy018 && tar xzf /tmp/comfy.tar.gz -C /opt/comfy018 --strip-components=1 \
    && rm /tmp/comfy.tar.gz

ARG COMFY_GGUF_REV=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/city96/ComfyUI-GGUF/tar.gz/$COMFY_GGUF_REV', '/tmp/gguf.tar.gz')" \
    && echo '688126d5c2b8c4ff061f56b23c3c6791ac01dc366e98d41ef1aaef374c36f283  /tmp/gguf.tar.gz' | sha256sum -c - \
    && mkdir /opt/comfy/gguf_nodes && tar xzf /tmp/gguf.tar.gz -C /opt/comfy/gguf_nodes --strip-components=1 \
    && rm /tmp/gguf.tar.gz
RUN python -m pip install --no-cache-dir --no-deps --target /opt/quanto optimum-quanto==0.2.7
COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && cd /opt && mkdir -p causal/qwen_edit_causal && cd causal \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ModelTC/Qwen-Image-Edit-Causal/tar.gz/$QWEN_EDIT_CAUSAL_REVISION', '/tmp/causal.tar.gz')" \
    && tar xzf /tmp/causal.tar.gz --strip-components=1 "Qwen-Image-Edit-Causal-$QWEN_EDIT_CAUSAL_REVISION/LICENSE" \
    && tar xzf /tmp/causal.tar.gz --strip-components=2 -C qwen_edit_causal \
        "Qwen-Image-Edit-Causal-$QWEN_EDIT_CAUSAL_REVISION/src/pipeline_qwenimage_edit_plus_causal.py" \
        "Qwen-Image-Edit-Causal-$QWEN_EDIT_CAUSAL_REVISION/src/transformer_qwenimage_edit_causal.py" \
    && rm /tmp/causal.tar.gz \
    && echo 'e4341b896cc0076e6a69e064659b928bef320feec4b3380a5a2374754e5a1295  qwen_edit_causal/pipeline_qwenimage_edit_plus_causal.py' | sha256sum -c - \
    && echo 'db7ca88de519fbed6c832f714b386b49a306302816e609edcff9622220c916b7  qwen_edit_causal/transformer_qwenimage_edit_causal.py' | sha256sum -c - \
    && echo 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  LICENSE' | sha256sum -c -
RUN . /tmp/model-sources.env \
    && mkdir /opt/twinflow && cd /opt/twinflow \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/inclusionAI/TwinFlow/tar.gz/$TWINFLOW_REVISION', '/tmp/twin.tar.gz')" \
    && echo 'fe2e83a1f0230d3f70e80b62793f4bd78f36cd3e02cf03d9f8c72734ce628611  /tmp/twin.tar.gz' | sha256sum -c - \
    && tar xzf /tmp/twin.tar.gz --strip-components=1 "TwinFlow-$TWINFLOW_REVISION/LICENSE" \
        "TwinFlow-$TWINFLOW_REVISION/unified_sampler.py" \
        "TwinFlow-$TWINFLOW_REVISION/diffusers_patch/qwen_image/modeling_qwen_image.py" \
        "TwinFlow-$TWINFLOW_REVISION/diffusers_patch/qwen_image/transformer_qwenimage.py" \
    && sed -i "s/\.cuda()/.to('npu:0')/g" diffusers_patch/qwen_image/modeling_qwen_image.py \
    && rm /tmp/twin.tar.gz
RUN apt-get update && apt-get install -y --no-install-recommends \
        xz-utils libvulkan1 libxrender1 libxi6 libxkbcommon0 libxcursor1 libxrandr2 libsm6 \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://download.blender.org/release/Blender5.2/blender-5.2.5-linux-x64.tar.xz', '/tmp/blender.tar.xz')" \
    && echo '6a93f1316ea794dec3027129fbc05f48b368184be25a8f993dd0301a6020a204  /tmp/blender.tar.xz' | sha256sum -c - \
    && mkdir /opt/blender && tar -xJf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender \
    && rm /tmp/blender.tar.xz && ln -s /opt/blender/blender /usr/local/bin/blender \
    && blender --version
RUN python -m pip install --no-cache-dir --no-deps --target /opt/comfy-qwen \
        comfy-aimdo==0.5.5 comfy-kitchen==0.2.35 pillow==12.3.0
COPY ascend910b/calcuis.patch /tmp/
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/calcuis/gguf/tar.gz/cb433968a4d42c59fc344d659ad94200b6c16689', '/tmp/calcuis.tar.gz')" \
    && echo 'f3c1b39493637427ba32151681f756e06b3ac0bed747808c476ba212cb0ddc40  /tmp/calcuis.tar.gz' | sha256sum -c - \
    && mkdir /opt/comfy-qwen/calcuis_nodes \
    && tar -xzf /tmp/calcuis.tar.gz --strip-components=1 -C /opt/comfy-qwen/calcuis_nodes \
    && cd /opt/comfy-qwen/calcuis_nodes/gguf_connector \
    && sed -i 's/\r$//' quant5a.py && patch -p1 < /tmp/calcuis.patch \
    && rm /tmp/calcuis.tar.gz /tmp/calcuis.patch
COPY ascend910b/city96.patch /tmp/
RUN cp -a /opt/comfy/gguf_nodes /opt/comfy-qwen/ \
    && cd /opt/comfy-qwen/gguf_nodes \
    && sed -i 's/\r$//' dequant.py && patch -p1 < /tmp/city96.patch \
    && rm /tmp/city96.patch
COPY ascend910b/sdnq.patch /tmp/
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/kanttouchthis/ComfyUI-SDNQ/tar.gz/911fe65f103870901e41058e1cd5b9bdcb85bf11', '/tmp/sdnq.tar.gz')" \
    && echo '603cf3dfa69c7f9f2cb8b1b60ebb0e8e96be8f04eb81ddb1ab3ab67b4fc84b7c  /tmp/sdnq.tar.gz' | sha256sum -c - \
    && mkdir -p /opt/comfy-qwen/sdnq \
    && tar -xzf /tmp/sdnq.tar.gz --strip-components=1 -C /opt/comfy-qwen/sdnq \
    && rm /tmp/sdnq.tar.gz \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/kanttouchthis/hqqsvd/tar.gz/3e687d53b22f4c8c81dc26dafc64173e25bea201', '/tmp/hqq.tar.gz')" \
    && echo '22773656b334f024f5699a9243c498e1023769a08f0dd22bc51ebf38ebdd9da4  /tmp/hqq.tar.gz' | sha256sum -c - \
    && mkdir -p /opt/comfy-qwen/sdnq \
    && tar -xzf /tmp/hqq.tar.gz --strip-components=1 -C /opt/comfy-qwen/sdnq --wildcards '*/hqqsvd/*.py' \
    && rm /tmp/hqq.tar.gz \
    && patch -d /opt/comfy-qwen/sdnq -p1 < /tmp/sdnq.patch \
    && rm /tmp/sdnq.patch
COPY layerstyle_geometry.py ascend910b/meitu.patch /tmp/
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/chflame163/ComfyUI_LayerStyle/tar.gz/c0fb64d0ebcb81c6c445a8af79ecee24bc3845b0', '/tmp/layer.tar.gz')" \
    && echo '374e1455e4a81372659ed0c3435175e894ae938c882260c53cb182495c150ff8  /tmp/layer.tar.gz' | sha256sum -c - \
    && mkdir -p /opt/comfy-qwen/geometry \
    && tar -xzf /tmp/layer.tar.gz --strip-components=1 -C /opt/comfy-qwen/geometry --wildcards '*/py/image_scale_by_aspect_ratio_v2.py' '*/py/imagefunc.py' '*/LICENSE' \
    && rm /tmp/layer.tar.gz \
    && cd /opt/comfy-qwen/geometry \
    && mv py/image_scale_by_aspect_ratio_v2.py __init__.py \
    && python /tmp/layerstyle_geometry.py py/imagefunc.py imagefunc.py \
    && cp -a /opt/ComfyUI /opt/meitu \
    && patch -d /opt/meitu -p1 < /tmp/meitu.patch \
    && rm -r py /tmp/meitu.patch /tmp/layerstyle_geometry.py
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/luguoli/ComfyUI-Qwen-Image-Integrated-KSampler/tar.gz/7cb9eae904234fd26d3240195eae01a2f0d1950f', '/tmp/sampler.tar.gz')" \
    && echo 'd98b398877b3f54b95c962e90fc043c98eccbe8f2d60b50c3f3f5646160a1ac4  /tmp/sampler.tar.gz' | sha256sum -c - \
    && mkdir -p /opt/comfy-qwen/qwen_sampler \
    && tar -xzf /tmp/sampler.tar.gz --strip-components=1 -C /opt/comfy-qwen/qwen_sampler --wildcards '*/__init__.py' '*/nodes.py' '*/utils.py' '*/cache.py' '*/LICENSE' \
    && rm /tmp/sampler.tar.gz \
    && sed -i '/from server import PromptServer/d; /PromptServer.instance.prompt_queue.set_flag/d' /opt/comfy-qwen/qwen_sampler/utils.py
COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/huggingface/diffusers/tar.gz/$TILE_DIFFUSERS_REV', '/tmp/tile.tar.gz')" \
    && echo '6b221da4a65b4bcab0f80b769e805fdae6828aa9a6d2149b60627d83cc462246  /tmp/tile.tar.gz' | sha256sum -c - \
    && mkdir /opt/controlnet-tile && cd /opt/controlnet-tile \
    && tar -xzf /tmp/tile.tar.gz --strip-components=3 "diffusers-$TILE_DIFFUSERS_REV/examples/community/stable_diffusion_controlnet_img2img.py" \
    && tar -xzf /tmp/tile.tar.gz --strip-components=1 "diffusers-$TILE_DIFFUSERS_REV/LICENSE" \
    && rm /tmp/model-sources.env /tmp/tile.tar.gz
ARG SEG_ROOM_REVISION=ba749e75940f6f90a123e8b0824fbd1fd2ab1379
RUN python -m pip install --no-cache-dir --no-deps --target /opt/seg-room \
        accelerate==0.18.0 diffusers==0.15.0 huggingface-hub==0.14.1 numpy==1.26.4 \
        opencv-python-headless==4.7.0.72 scipy==1.10.0 tokenizers==0.13.3 transformers==4.28.0
RUN cd /opt/seg-room \
    && for file in colors.py helpers.py stable_diffusion_controlnet_inpaint_img2img.py; do \
        python -c "from urllib.request import urlretrieve; urlretrieve('https://huggingface.co/spaces/controlnet-interior-design/controlnet-seg/resolve/$SEG_ROOM_REVISION/$file', '$file')" || exit 1; \
    done \
    && sed -i 's/torch\.cuda\.empty_cache/torch.npu.empty_cache/' helpers.py stable_diffusion_controlnet_inpaint_img2img.py
RUN python -m pip install --no-cache-dir --no-deps --target /opt/pixart \
        beautifulsoup4==4.12.3 ftfy==6.3.1 wcwidth==0.2.13
COPY drawatoon.env /tmp/
RUN . /tmp/drawatoon.env \
    && cd /opt/pixart \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://huggingface.co/fumeisama/drawatoon-v1/resolve/$DRAWATOON_REVISION/transformer/pixart_transformer_modified.py', 'drawatoon_transformer.py')" \
    && echo 'f5843809341c9058d2e87b7fa1326f66ca235f31f56e91bf27b06a04b9e471a8  drawatoon_transformer.py' | sha256sum -c - \
    && echo 'from drawatoon_transformer import PixArtTransformer2DModel' > pixart_transformer_modified.py \
    && cp /usr/share/common-licenses/Apache-2.0 LICENSE.drawatoon \
    && rm /tmp/drawatoon.env

COPY ascend910b/wan_vae.patch /tmp/
RUN mkdir /opt/wan-vae \
    && cp /opt/ComfyUI/comfy/ldm/wan/vae.py /opt/wan-vae/wan_vae.py \
    && patch -d /opt/wan-vae -p1 < /tmp/wan_vae.patch \
    && rm /tmp/wan_vae.patch

COPY --from=ffmpeg44 /opt/ffmpeg44 /opt/ffmpeg44
RUN python -m pip install --no-cache-dir --no-deps imageio==2.37.4 imageio-ffmpeg==0.6.0

ARG RMBG_REV=2e001e616706616f00b0afd5d150736d79721fca
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/1038lab/ComfyUI-RMBG/tar.gz/$RMBG_REV', '/tmp/rmbg.tar.gz')" \
    && echo '8838ddd79a538f763872f8d0a0bff612d47b0b850aef317d5049496cd16d3f1c  /tmp/rmbg.tar.gz' | sha256sum -c - \
    && mkdir /opt/rmbg \
    && tar xzf /tmp/rmbg.tar.gz -C /opt/rmbg --strip-components=1 \
        "ComfyUI-RMBG-$RMBG_REV/LICENSE" "ComfyUI-RMBG-$RMBG_REV/AILab_RMBG.py" \
    && rm /tmp/rmbg.tar.gz

# VBench runs on CPU with its own Transformers and NumPy versions.
RUN python -m pip install --no-cache-dir --no-deps decord==0.6.0
COPY ascend910b/vbench.txt /tmp/vbench.txt
# Import MUSIQ directly so the registry does not load unrelated face restoration models.
RUN python -m pip install --no-cache-dir --no-build-isolation --no-deps --target /opt/vbench -r /tmp/vbench.txt \
    && cd /opt/vbench/pyiqa && truncate -s 0 __init__.py archs/__init__.py data/__init__.py
COPY evaluator-sources.env ascend910b/detectron2.patch /tmp/
RUN . /tmp/evaluator-sources.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/dino/tar.gz/$DINO_REVISION', '/tmp/dino.tgz'); urlretrieve('https://codeload.github.com/facebookresearch/detectron2/tar.gz/v0.6', '/tmp/detectron.tgz')" \
    && echo '9757fed05fa32acc2116ea038185f08409d5e854573e70f41909a358b70d1004  /tmp/detectron.tgz' | sha256sum -c - \
    && mkdir /opt/dino \
    && tar xzf /tmp/dino.tgz --strip-components=1 -C /opt/dino --wildcards '*/hubconf.py' '*/vision_transformer.py' '*/utils.py' '*/LICENSE' \
    && tar xzf /tmp/detectron.tgz --strip-components=1 -C /opt/vbench detectron2-0.6/detectron2 detectron2-0.6/LICENSE \
    && patch --fuzz=0 -p1 -d /opt/vbench < /tmp/detectron2.patch \
    && rm /tmp/dino.tgz /tmp/detectron.tgz

# VideoX-Fun uses SDPA and keeps the complex RoPE table on CPU.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/wan \
        transformers==4.51.3 tokenizers==0.21.4 imageio==2.38.0 opencv-python-headless==5.0.0.93 timm==1.0.22
COPY video-sources.env videox-fun/install.sh ascend910b/videox-fun.patch /tmp/
RUN . /tmp/video-sources.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/aigc-apps/VideoX-Fun/tar.gz/$VIDEOX_FUN_REVISION', '/tmp/videox.tgz')" \
    && tar xzf /tmp/videox.tgz -C /tmp \
    && VIDEOX_SOURCE="/tmp/VideoX-Fun-$VIDEOX_FUN_REVISION" VIDEOX_FUN_REVISION="$VIDEOX_FUN_REVISION" bash /tmp/install.sh \
    && patch --fuzz=0 -p1 -d /opt/tianyi/videox-fun < /tmp/videox-fun.patch \
    && rm -rf "/tmp/VideoX-Fun-$VIDEOX_FUN_REVISION" /tmp/videox.tgz
RUN python -m pip install --no-cache-dir --no-deps --target /opt/vbench dreamsim==0.2.1 open-clip-torch==3.3.0 \
    && . /tmp/evaluator-sources.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/co-tracker/tar.gz/$COTRACKER_REVISION', '/tmp/cotracker.tgz')" \
    && mkdir /opt/cotracker \
    && tar xzf /tmp/cotracker.tgz -C /opt/cotracker --strip-components=1 --wildcards '*/hubconf.py' '*/cotracker' '*/LICENSE.md' \
    && ln -s /opt/cotracker /opt/vbench/vbench2_beta_i2v/third_party \
    && rm /tmp/cotracker.tgz

COPY model-sources.env da3-depth-imports.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/da3 && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/$DA3_REVISION', '/tmp/da3.tgz')" \
    && tar xzf /tmp/da3.tgz --strip-components=1 -C "$root" --wildcards '*/src' '*/LICENSE' \
    && patch --fuzz=0 -d "$root/src/depth_anything_3" -p1 < /tmp/da3-depth-imports.patch \
    && sed -i 's/torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16/torch.bfloat16/;s/device.type == "cuda"/device.type == "npu"/;s/torch.cuda.synchronize/torch.npu.synchronize/g' "$root/src/depth_anything_3/api.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        addict==2.4.0 h5py==3.14.0 omegaconf==2.3.1 opencv-python-headless==5.0.0.93 timm==1.0.22 \
    && rm /tmp/da3.tgz /tmp/da3-depth-imports.patch

ARG TRIPOSR_REVISION=107cefdc244c39106fa830359024f6a2f1c78871
COPY triposr-inference.patch /tmp/
RUN root=/opt/tianyi/triposr \
    && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/VAST-AI-Research/TripoSR/tar.gz/$TRIPOSR_REVISION', '/tmp/tsr.tgz')" \
    && tar -xzf /tmp/tsr.tgz -C "$root" --strip-components=1 --wildcards '*/tsr' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/triposr-inference.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" trimesh==4.5.3 \
    && rm /tmp/triposr-inference.patch /tmp/tsr.tgz

COPY model-sources.env sana-c500-imports.patch ascend910b/sana.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/sana && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/NVlabs/Sana/tar.gz/$SANA_IMAGE_REVISION', '/tmp/sana.tgz'); urlretrieve('https://codeload.github.com/open-mmlab/mmcv/tar.gz/$SANA_MMCV_REVISION', '/tmp/mmcv.tgz')" \
    && tar -xzf /tmp/sana.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/diffusion' '*/sana/tools' '*/configs/sana_config' '*/scripts/inference.py' '*/tools/download.py' \
    && touch "$root/scripts/__init__.py" "$root/tools/__init__.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/sana-c500-imports.patch \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/sana.patch \
    && sed -i '/^__version__\|^from diffusion.scheduler.dpm_solver import DPMS/!d' "$root/diffusion/__init__.py" \
    && truncate -s 0 "$root/diffusion/data/__init__.py" "$root/diffusion/data/datasets/__init__.py" \
    && tar -xzf /tmp/mmcv.tgz -C "$root" --strip-components=1 "mmcv-$SANA_MMCV_REVISION/mmcv" \
    && tar -xOzf /tmp/mmcv.tgz "mmcv-$SANA_MMCV_REVISION/LICENSE" > "$root/mmcv/LICENSE" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        pyrallis==0.3.1 typing-inspect==0.9.0 mypy-extensions==1.1.0 termcolor==2.5.0 \
        yapf==0.43.0 platformdirs==4.3.8 tomli==2.4.1 pytz==2025.2 \
    && rm /tmp/sana.tgz /tmp/mmcv.tgz /tmp/model-sources.env /tmp/sana-c500-imports.patch /tmp/sana.patch

ARG PROJECTED_GAN_REVISION=e1c246b8bdce4fac3c2bfcb69df309fc27df9b86
RUN root=/opt/tianyi/projected-gan \
    && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/autonomousvision/projected-gan/tar.gz/$PROJECTED_GAN_REVISION', '/tmp/projected.tgz')" \
    && tar xzf /tmp/projected.tgz -C "$root" --strip-components=1 --wildcards \
        '*/pg_modules/blocks.py' '*/pg_modules/networks_fastgan.py' '*/LICENCE' \
    && rm /tmp/projected.tgz
RUN python -m pip install --no-cache-dir --no-deps --target /opt/fid \
        torchmetrics==1.5.2 torch-fidelity==0.3.0 lightning-utilities==0.15.2

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/genforce && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/genforce/genforce/tar.gz/$GENFORCE_COMMIT', '/tmp/genforce.tgz')" \
    && tar xzf /tmp/genforce.tgz -C "$root" --strip-components=1 \
        "genforce-$GENFORCE_COMMIT/models/stylegan_generator.py" "genforce-$GENFORCE_COMMIT/models/sync_op.py" \
        "genforce-$GENFORCE_COMMIT/LICENSE" \
    && touch "$root/models/__init__.py" \
    && rm /tmp/genforce.tgz /tmp/model-sources.env

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/k-diffusion && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/crowsonkb/k-diffusion/tar.gz/$DIFFREE_K_DIFFUSION_REVISION', '/tmp/k-diffusion.tgz')" \
    && tar xzf /tmp/k-diffusion.tgz -C "$root" --strip-components=1 --wildcards \
        '*/k_diffusion/external.py' '*/k_diffusion/sampling.py' '*/k_diffusion/utils.py' \
    && tar xOzf /tmp/k-diffusion.tgz "k-diffusion-$DIFFREE_K_DIFFUSION_REVISION/LICENSE" > "$root/k_diffusion/LICENSE" \
    && echo 'from . import external' > "$root/k_diffusion/__init__.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" torchdiffeq==0.2.5 \
    && rm /tmp/k-diffusion.tgz /tmp/model-sources.env

RUN python -m pip install --no-cache-dir --no-deps --target /opt/sdxs \
        transformers==5.8.1 tokenizers==0.22.1 huggingface-hub==1.32.0 peft==0.21.0 \
        httpx==0.28.1 httpcore==1.0.9 h11==0.16.0 anyio==4.10.0 sniffio==1.3.1 exceptiongroup==1.3.0

ARG INTERNAL_GUIDANCE_REVISION=d048cc3e132001636dd35114720c4754295d1e52
RUN root=/opt/tianyi/sit/internal_guidance && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/CVL-UESTC/Internal-Guidance/tar.gz/$INTERNAL_GUIDANCE_REVISION', '/tmp/sit.tgz')" \
    && tar xzf /tmp/sit.tgz -C "$root" --strip-components=2 --wildcards '*/SiT/models/sit.py' '*/SiT/samplers.py' \
    && tar xOzf /tmp/sit.tgz "Internal-Guidance-$INTERNAL_GUIDANCE_REVISION/LICENSE.txt" > "$root/LICENSE.txt" \
    && sed -i -e '/^def euler_maruyama_ig_sampler(/a\        stream,' \
        -e '/^def euler_maruyama_ig_sampler(/,$s/torch.randn_like(x_cur).to(device)/stream(*x_cur.shape)/' "$root/samplers.py" \
    && rm /tmp/sit.tgz

ARG SIT_REDI_REVISION=58c65a8b8efdd613e8174c2ea924e89c953732ca
RUN root=/opt/tianyi/redi && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/zelaki/ReDi/tar.gz/$SIT_REDI_REVISION', '/tmp/redi.tgz')" \
    && tar xzf /tmp/redi.tgz -C "$root" --strip-components=1 --wildcards '*/models.py' '*/transport/*.py' \
    && sed -i 's/torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, c)/block(x, c)/' "$root/models.py" \
    && rm /tmp/redi.tgz

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/commavq && mkdir -p "$root/commavq" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/commaai/commavq/tar.gz/$COMMAVQ_REVISION', '/tmp/commavq.tgz')" \
    && tar xzf /tmp/commavq.tgz -C "$root/commavq" --strip-components=2 --wildcards '*/utils/gpt.py' '*/utils/vqvae.py' \
    && tar xOzf /tmp/commavq.tgz "commavq-$COMMAVQ_REVISION/LICENSE" > "$root/commavq/LICENSE" \
    && rm /tmp/commavq.tgz /tmp/model-sources.env

ARG LTX_VIDEO_REV=61ee82b23b18b6d7665c665bef47dbc270215f7d
RUN python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Lightricks/ComfyUI-LTXVideo/tar.gz/$LTX_VIDEO_REV', '/tmp/ltx.tgz')" \
    && echo 'aec9f7629a9ab6c14294db88986942b443d54d35f5df3c5282dbf895b961cc43  /tmp/ltx.tgz' | sha256sum -c - \
    && mkdir /opt/comfy/ltx_video \
    && tar xzf /tmp/ltx.tgz -C /opt/comfy/ltx_video --strip-components=1 --wildcards '*/LICENSE' '*/nodes_registry.py' '*/tiled_vae_decode.py' '*/latents.py' '*/iclora_attention.py' '*/iclora.py' '*/tiled_fusion_plan.py' \
    && rm /tmp/ltx.tgz

# The 910B can round in FP16 but needs a host cast to store the final FP8 bytes.
RUN source_file=/opt/comfy/comfy_kitchen/backends/eager/quantization.py \
    && grep -q 'return sign.to(output_type)' "$source_file" \
    && sed 's/return sign.to(output_type)/return sign.cpu().to(output_type).view(torch.uint8).to(sign.device).view(output_type)/' \
        "$source_file" > /opt/comfy/ltx_video/quantization.py

COPY meissonic.env /tmp/
RUN . /tmp/meissonic.env \
    && package=/opt/sd1/tianyi_meissonic \
    && mkdir -p "$package" && touch "$package/__init__.py" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/viiika/Meissonic/tar.gz/$MEISSONIC_REVISION', '/tmp/meissonic.tgz')" \
    && tar xzf /tmp/meissonic.tgz -C "$package" --strip-components=2 --wildcards '*/src/pipeline.py' '*/src/scheduler.py' '*/src/transformer.py' \
    && tar xOzf /tmp/meissonic.tgz "Meissonic-$MEISSONIC_REVISION/LICENSE" > "$package/LICENSE" \
    && sed -i -e 's/^from src\.scheduler import/from .scheduler import/' -e 's/^from src\.transformer import/from .transformer import/' "$package/pipeline.py" \
    && weights="https://huggingface.co/MeissonFlow/Meissonic/resolve/$MEISSONIC_MODEL_REVISION" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('$weights/scheduler/scheduler.py', '$package/checkpoint_scheduler.py')" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('$weights/transformer/transformer.py', '$package/checkpoint_transformer.py')" \
    && sed -i -e 's/torch.zeros_like(t, device=device).uniform_(0, 1, generator=generator)/sampler.uniform(t, generator)/' -e 's/torch.multinomial(probs_/sampler.multinomial(probs_/' \
        "$package/scheduler.py" "$package/checkpoint_scheduler.py" \
    && rm /tmp/meissonic.tgz /tmp/meissonic.env

ARG ZIPMO_REVISION=d0f8b4b9db8a2ee43b7a5fa751de66e1c5d29ff2
RUN root=/opt/tianyi/zipmo && mkdir -p "$root" \
    && source="long-term-motion-$ZIPMO_REVISION" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/CompVis/long-term-motion/tar.gz/$ZIPMO_REVISION', '/tmp/zipmo.tgz')" \
    && tar xzf /tmp/zipmo.tgz -C "$root" --strip-components=1 "$source/README.md" "$source/zipmo" "$source/scripts/eval.py" \
    && rm /tmp/zipmo.tgz \
    && sed -i '/dino: nn.Module = torch.hub.load/d; /self.model.load_state_dict(dino.state_dict())/d' "$root/zipmo/dino.py" \
    && sed -i '/^import wandb$/d; /            wandb.log/i\            import wandb' "$root/zipmo/vae.py" \
    && sed -i '/def denormalize_latents/,/return latents.to(dtype)/{s/latents.to(torch.float64)/device = latents.device\n        latents = latents.cpu().double()/;s/return latents.to(dtype)/return latents.to(dtype).to(device)/;}' "$root/zipmo/planner.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        fire==0.7.1 termcolor==2.5.0 jaxtyping==0.3.7 wadler-lindig==0.1.7

ARG IPADAPTER_INSTRUCT_REVISION=57efbe40a4a05d5688a869804244f9312a660efb
RUN root=/opt/tianyi/ipadapter-instruct && mkdir -p "$root" \
    && source="IP-Adapter-Instruct-$IPADAPTER_INSTRUCT_REVISION" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/unity-research/IP-Adapter-Instruct/tar.gz/$IPADAPTER_INSTRUCT_REVISION', '/tmp/ipadapter.tgz')" \
    && tar xzf /tmp/ipadapter.tgz -C "$root" --strip-components=1 "$source/ip_adapter" "$source/LICENSE" \
    && rm /tmp/ipadapter.tgz

RUN python -m pip install --no-cache-dir --target /opt/maxim \
    tensorflow-cpu==2.17.1 tf2onnx==1.16.1 onnx==1.17.0 numpy==1.26.4

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/onereward && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/bytedance/OneReward/tar.gz/$ONEREWARD_REV', '/tmp/one.tgz')" \
    && tar xzf /tmp/one.tgz -C "$root" --strip-components=1 "OneReward-$ONEREWARD_REV/src/pipeline_flux_fill_with_cfg.py" "OneReward-$ONEREWARD_REV/LICENSE" \
    && rm /tmp/one.tgz /tmp/model-sources.env

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/vibe && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ai-forever/VIBE/tar.gz/$VIBE_REVISION', '/tmp/vibe.tgz')" \
    && tar xzf /tmp/vibe.tgz -C "$root" --strip-components=1 "VIBE-$VIBE_REVISION/vibe" "VIBE-$VIBE_REVISION/LICENSE" \
    && rm /tmp/vibe.tgz /tmp/model-sources.env \
    && python -m pip install --no-cache-dir --no-deps --target "$root" loguru==0.7.3

ARG QWEN2VL_FLUX_REVISION=57e049024e9924f9295624c7001d32ce18c4db96
COPY qwen2vl-flux-a100.patch /tmp/qwen2vl-flux-a100.patch
RUN root=/opt/tianyi/qwen2vl-flux \
    && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/erwold/qwen2vl-flux/tar.gz/$QWEN2VL_FLUX_REVISION', '/tmp/qwen2vl-flux.tgz')"  \
    && tar -xzf /tmp/qwen2vl-flux.tgz -C "$root" --strip-components=1 --exclude='*/__pycache__' \
        --wildcards '*/LICENSE' '*/model.py' '*/flux' '*/qwen2_vl' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/qwen2vl-flux-a100.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" transformers==4.45.0 tokenizers==0.20.3 diffusers==0.30.1 \
    && rm /tmp/qwen2vl-flux.tgz /tmp/qwen2vl-flux-a100.patch

COPY model-sources.env /tmp/model-sources.env
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/stream3r && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/NIRVANALAN/STream3R/tar.gz/$STREAM3R_REVISION', '/tmp/stream3r.tgz')" \
    && tar -xzf /tmp/stream3r.tgz -C "$root" --strip-components=1 --wildcards '*/stream3r' '*/LICENSE' \
    && rm /tmp/stream3r.tgz /tmp/model-sources.env

ARG LOGER_REVISION=7685b7a41949e62ed8a69309642465aee4cb89ba
COPY ascend910b/loger.patch /tmp/loger.patch
RUN root=/opt/tianyi/loger && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Junyi42/LoGeR/tar.gz/$LOGER_REVISION', '/tmp/loger.tgz')" \
    && tar -xzf /tmp/loger.tgz -C "$root" --strip-components=1 --wildcards '*/loger' '*/README.md' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/loger.patch \
    && rm /tmp/loger.tgz /tmp/loger.patch

# Start fresh layer stacks so the shared image fits overlay2 on Docker hosts.
FROM scratch AS ascend_env
ENV PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 \
    HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
    PYTHONPATH=/opt/huggingnft OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
CMD ["python3"]

FROM ascend_env AS ascend_pipelines
COPY --from=ascend_packages / /

COPY model-sources.env /opt/tianyi/
COPY mv-dust3r-inference.patch /tmp/mv-dust3r-inference.patch
RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/mv-dust3r && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/mvdust3r/tar.gz/$MV_DUST3R_REVISION', '/tmp/mv-dust3r.tgz')" \
    && tar -xzf /tmp/mv-dust3r.tgz --strip-components=1 -C "$root" --wildcards '*/dust3r' '*/croco' '*/LICENSE' \
    && rm /tmp/mv-dust3r.tgz \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/mv-dust3r-inference.patch \
    && rm /tmp/mv-dust3r-inference.patch \
    && python -m pip install --no-cache-dir --no-deps roma==1.6.1 \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g' "$root/dust3r/inference.py" "$root/dust3r/model.py"

RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/align3r && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/jiah-cloud/Align3R/tar.gz/$ALIGN3R_REVISION', '/tmp/align3r.tgz')" \
    && tar -xzf /tmp/align3r.tgz --strip-components=1 -C "$root" --wildcards '*/dust3r' '*/croco/models' '*/third_party/ml-depth-pro/src' '*/LICENSE' '*/third_party/ml-depth-pro/ACKNOWLEDGEMENTS.md' \
    && rm /tmp/align3r.tgz \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" pillow-heif==1.1.1 \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g;s/\.cuda()/.npu()/g' "$root/dust3r/inference.py" "$root/dust3r/model.py"

COPY monst3r-inference-imports.patch /tmp/monst3r-inference-imports.patch
RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/monst3r && mkdir -p "$root/croco" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/junyi42/monst3r/tar.gz/$MONST3R_REVISION', '/tmp/monst3r.tgz')" \
    && tar -xzf /tmp/monst3r.tgz --strip-components=1 -C "$root" --wildcards '*/dust3r' '*/LICENSE' \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/junyi42/croco/tar.gz/$MONST3R_CROCO_REVISION', '/tmp/croco.tgz')" \
    && tar -xzf /tmp/croco.tgz --strip-components=1 -C "$root/croco" --wildcards '*/models' '*/LICENSE' \
    && rm /tmp/monst3r.tgz /tmp/croco.tgz \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/monst3r-inference-imports.patch \
    && rm /tmp/monst3r-inference-imports.patch \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g' "$root/dust3r/inference.py" "$root/dust3r/model.py"

ARG FAST3R_REVISION=33104d4b5b8df43795ecded236194958bbdac572
COPY fast3r-inference.patch fast3r-camera.py /tmp/
RUN root=/opt/tianyi/fast3r && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/fast3r/tar.gz/$FAST3R_REVISION', '/tmp/fa.tgz')" \
    && tar -xzf /tmp/fa.tgz -C "$root" --strip-components=1 --wildcards '*/fast3r' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/fast3r-inference.patch \
    && python /tmp/fast3r-camera.py "$root" \
    && rm /tmp/fast3r-inference.patch /tmp/fast3r-camera.py \
    && rm /tmp/fa.tgz \
    && sed -i 's/torch\.autocast("cuda"/torch.autocast("npu"/g' "$root/fast3r/croco/models/blocks.py" "$root/fast3r/models/components/llama.py"

ARG RELOC3R_REVISION=761fac648e9c21fd7dcda01ab2ccd4fc20058102
ARG RELOC3R_CROCO_REVISION=d7de0705845239092414480bd829228723bf20de
COPY ascend910b/reloc3r.patch /tmp/reloc3r.patch
RUN root=/opt/tianyi/reloc3r \
    && mkdir -p "$root/croco" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ffrivera0/reloc3r/tar.gz/$RELOC3R_REVISION', '/tmp/re.tgz')" \
    && tar -xzf /tmp/re.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/reloc3r' \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/naver/croco/tar.gz/$RELOC3R_CROCO_REVISION', '/tmp/re.tgz')" \
    && tar -xzf /tmp/re.tgz -C "$root/croco" --strip-components=1 --wildcards '*/LICENSE' '*/NOTICE' '*/models' \
    && rm /tmp/re.tgz \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g;s/torch\.backends\.cuda\.matmul\.allow_tf32 = True.*/torch.npu.matmul.allow_hf32 = True/' "$root/reloc3r/reloc3r_relpose.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/reloc3r.patch \
    && rm /tmp/reloc3r.patch

COPY fashion-tb-kj.py /opt/tianyi/fashion-tb-nodes/KJResize/__init__.py
RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/fashion-tb-nodes/KJResize \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/kijai/ComfyUI-KJNodes/tar.gz/$FASHION_TB_KJ_REVISION', '/tmp/kj.tgz')" \
    && tar -xzf /tmp/kj.tgz --strip-components=2 -C "$root" --wildcards '*/nodes/image_nodes.py' \
    && tar -xzf /tmp/kj.tgz --strip-components=1 -C "$root" --wildcards '*/LICENSE' \
    && rm /tmp/kj.tgz

ARG FINEGRAIN_REVISION=2b2af644d4420728541baf7ceef125e10708c800
RUN root=/opt/tianyi/finegrain-placement \
    && python -m pip install --no-cache-dir --no-deps --target "$root" protobuf==5.29.5 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/finegrain-ai/finegrain-toolbox/tar.gz/$FINEGRAIN_REVISION', '/tmp/finegrain.tgz')" \
    && tar -xzf /tmp/finegrain.tgz -C "$root" --strip-components=2 --wildcards '*/src/finegrain_toolbox' \
    && rm /tmp/finegrain.tgz

RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/aura-sr && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/fal-ai/aura-sr/tar.gz/$AURASR_REVISION', '/tmp/aura-sr.tgz')" \
    && tar -xzf /tmp/aura-sr.tgz --strip-components=1 -C "$root" --wildcards '*/aura_sr.py' '*/LICENSE.md' '*/README.md' \
    && rm /tmp/aura-sr.tgz

RUN . /tmp/evaluator-sources.env \
    && root=/opt/tianyi/wam && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/watermark-anything/tar.gz/$WATERMARK_ANYTHING_REVISION', '/tmp/wam.tgz')" \
    && echo '8cea97816919ff89dc58720614f71058c48a0184f7b1d2e94a788141eb7a990d  /tmp/wam.tgz' | sha256sum -c \
    && tar -xzf /tmp/wam.tgz -C "$root" --strip-components=1 --wildcards \
        '*/watermark_anything' '*/configs' '*/checkpoints/params.json' '*/notebooks/inference_utils.py' '*/LICENSE' '*/LICENSE-COCO' \
    && sed -i "s|\"configs/|\"$root/configs/|g" "$root/checkpoints/params.json" \
    && sed -i 's/resize = transforms.Resize((h,w), interpolation=transforms.InterpolationMode.BILINEAR)/resize = transforms.Resize((h,w), interpolation=transforms.InterpolationMode.BILINEAR, antialias=False)/g' "$root/watermark_anything/models/wam.py" \
    && rm /tmp/wam.tgz

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/wam \
        matplotlib==3.10.9 contourpy==1.3.2 cycler==0.12.1 fonttools==4.60.1 kiwisolver==1.4.9 \
        pyparsing==3.2.5 python-dateutil==2.9.0.post0 scikit-learn==1.7.2 joblib==1.5.2 threadpoolctl==3.6.0 six==1.17.0

ARG LIGHTNINGDIT_REVISION=f315f25b6aaad600b4d8e50a8167ce06f2e957f3
RUN root=/opt/tianyi/lightningdit && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/hustvl/LightningDiT/tar.gz/$LIGHTNINGDIT_REVISION', '/tmp/lightningdit.tgz')" \
    && tar -xzf /tmp/lightningdit.tgz -C "$root" --strip-components=1 --wildcards \
        '*/models/*.py' '*/transport/*.py' '*/tokenizer/__init__.py' '*/tokenizer/autoencoder.py' '*/LICENSE' \
    && ln -s /opt/wan/timm /opt/vbench/fairscale "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" torchdiffeq==0.2.5 \
    && rm /tmp/lightningdit.tgz

RUN python -m pip install --no-cache-dir --no-deps msgpack==1.1.1

COPY dalle-jax-api.patch /tmp/dalle-jax-api.patch
RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/dalle && mkdir -p "$root" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        jax==0.6.2 jaxlib==0.6.2 opt_einsum==3.4.0 emoji==2.14.1 Unidecode==1.4.0 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/borisdayma/dalle-mini/tar.gz/$DALLE_MINI_REVISION', '/tmp/dalle.tgz')" \
    && tar -xzf /tmp/dalle.tgz -C "$root" --strip-components=2 "dalle-mini-$DALLE_MINI_REVISION/src/dalle_mini" \
    && tar -xOzf /tmp/dalle.tgz "dalle-mini-$DALLE_MINI_REVISION/LICENSE" > "$root/LICENSE" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/dalle-jax-api.patch \
    && mv "$root/dalle_mini/model/text.py" "$root/dalle_text.py" \
    && rm -r "$root/dalle_mini" /tmp/dalle.tgz /tmp/dalle-jax-api.patch

COPY ip-adapter.env /tmp/ip-adapter.env
RUN . /tmp/ip-adapter.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/tencent-ailab/IP-Adapter/tar.gz/$IP_ADAPTER_REVISION', '/tmp/ip-adapter.tgz')" \
    && echo 'c9fbf9fdc45d976e022bde119a6ac5a1a58a8cced488d7855becf64235b2c22d  /tmp/ip-adapter.tgz' | sha256sum -c - \
    && mkdir /opt/tianyi/ip-adapter \
    && tar xzf /tmp/ip-adapter.tgz -C /opt/tianyi/ip-adapter --strip-components=1 \
        "IP-Adapter-$IP_ADAPTER_REVISION/ip_adapter" "IP-Adapter-$IP_ADAPTER_REVISION/LICENSE" \
    && rm /tmp/ip-adapter.tgz /tmp/ip-adapter.env

RUN . /opt/tianyi/model-sources.env \
    && mkdir -p /opt/tianyi/emu35/emu35 && cd /opt/tianyi/emu35/emu35 \
    && url="https://huggingface.co/BAAI/Emu3.5-VisionTokenizer/resolve/$EMU35_VQ_REVISION" \
    && for file in configuration_emu3p5visionvq.py modeling_emu3p5visionvq.py; do \
        python -c "from urllib.request import urlretrieve; urlretrieve('$url/$file', '$file')" || exit 1; \
    done \
    && echo 'e70ed20e2bac63448cc5b665d27a5783ba07e20d0569e0aa3c466a3edb6e55e0  configuration_emu3p5visionvq.py' | sha256sum -c - \
    && echo 'defa797e94651c95169d2506cb638708a0a43dce23232551df3503100f0a46c5  modeling_emu3p5visionvq.py' | sha256sum -c - \
    && cp /usr/share/common-licenses/Apache-2.0 LICENSE

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/flax \
        absl-py==2.3.1 flax==0.10.7 msgpack==1.1.2 treescope==0.1.10 rich==13.9.4 \
        markdown-it-py==3.0.0 mdurl==0.1.2 Pygments==2.19.2

RUN python -m pip install --no-cache-dir --no-deps --target /opt/face-mesh \
        mediapipe==0.10.18 protobuf==4.25.8 attrs==26.1.0 absl-py==2.5.0 flatbuffers==24.3.25

ARG SD_IMAGE_CONDITIONED_REVISION=c63ca47a9229ff4e43be391500a0e36c472044bf
ARG OPENAI_CLIP_REVISION=d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
RUN mkdir -p /opt/tianyi/sd-image-conditioned && cd /opt/tianyi/sd-image-conditioned \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/justinpinkney/stable-diffusion/tar.gz/$SD_IMAGE_CONDITIONED_REVISION', 'sd.tar.gz'); urlretrieve('https://codeload.github.com/openai/CLIP/tar.gz/$OPENAI_CLIP_REVISION', 'clip.tar.gz')" \
    && tar -xzf clip.tar.gz --strip-components=1 "CLIP-$OPENAI_CLIP_REVISION/clip" "CLIP-$OPENAI_CLIP_REVISION/LICENSE" \
    && mv LICENSE clip/ \
    && tar -xzf sd.tar.gz --strip-components=1 "stable-diffusion-$SD_IMAGE_CONDITIONED_REVISION"/LICENSE "stable-diffusion-$SD_IMAGE_CONDITIONED_REVISION"/ldm "stable-diffusion-$SD_IMAGE_CONDITIONED_REVISION"/configs/stable-diffusion/sd-image-condition-finetune.yaml \
    && rm sd.tar.gz clip.tar.gz \
    && sed -i '/^import pytorch_lightning/d; /^from pytorch_lightning/d; /^from taming.modules.vqvae/d; /@rank_zero_only/d; s/pl.LightningModule/torch.nn.Module/g' ldm/models/autoencoder.py ldm/models/diffusion/ddpm.py \
    && sed -i '/^class DDPM(/a\    @property\n    def device(self):\n        return self.betas.device' ldm/models/diffusion/ddpm.py \
    && sed -i 's/torch.device("cuda")/self.model.device/g' ldm/models/diffusion/plms.py \
    && sed -i '/^from ldm.modules.x_transformer/d; /^class IdentityEncoder/,/^class FrozenCLIPImageEmbedder/{ /^class FrozenCLIPImageEmbedder/!d; }; /^from torchvision import transforms/,$d' ldm/modules/encoders/modules.py
RUN python -m pip install --no-cache-dir --no-deps --target /opt/qr-art qrcode==7.4.2 pypng==0.20220715.0
RUN python -m pip install --no-cache-dir --no-deps --target /opt/sam segment-anything==1.0 numpy==1.26.4

RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/nitro-e && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/AMD-AGI/Nitro-E/tar.gz/$NITRO_E_REVISION', '/tmp/nitro-e.tgz')" \
    && source="Nitro-E-$NITRO_E_REVISION" \
    && tar -xzf /tmp/nitro-e.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/core/__init__.py" "$source/core/models" \
    && sed -i "s/'cuda'/'npu:0'/g" "$root/core/models/emmdit_pipeline.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" diffusers==0.32.2 soupsieve==2.6 \
    && rm /tmp/nitro-e.tgz

ARG STYLEGAN3_REVISION=c233a919a6faee6e36a316ddd4eddababad1adf9
RUN mkdir -p /opt/tianyi/stylegan3 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/NVlabs/stylegan3/tar.gz/$STYLEGAN3_REVISION', '/tmp/stylegan3.tar.gz')" \
    && tar -xzf /tmp/stylegan3.tar.gz -C /opt/tianyi/stylegan3 --strip-components=1 \
        --wildcards '*/LICENSE.txt' '*/dnnlib' '*/torch_utils' '*/training/__init__.py' '*/training/networks_stylegan2.py' \
    && rm /tmp/stylegan3.tar.gz

ARG NEON_EDM_REVISION=754f12ba7cf4f6a1e72827848e09cea9a0bd14ae
RUN mkdir -p /opt/tianyi/neon && cd /opt/tianyi/neon \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/VITA-Group/Neon/tar.gz/$NEON_EDM_REVISION', 'neon.tar.gz')" \
    && tar -xzf neon.tar.gz --strip-components=1 "Neon-$NEON_EDM_REVISION/LICENSE" \
        "Neon-$NEON_EDM_REVISION/edm/generate.py" "Neon-$NEON_EDM_REVISION/edm/dnnlib" "Neon-$NEON_EDM_REVISION/edm/torch_utils" \
    && rm neon.tar.gz
RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/neon/edm click==8.0.3

ARG ENERGY_MATCHING_REVISION=4fb994498d379324b4bfe67ee353105f0d1e3541
RUN root=/opt/tianyi/energy-matching \
    && python -m pip install --no-cache-dir --no-deps --target "$root" torchcfm==1.0.7 trampoline==0.1.2 \
    && sed -i '/^from .conditional_flow_matching import /d' "$root/torchcfm/__init__.py" \
    && cd "$root" \
    && python -c "from urllib.request import urlretrieve; base='https://raw.githubusercontent.com/m1balcerak/EnergyMatching/$ENERGY_MATCHING_REVISION/'; urlretrieve(base+'experiments/cifar10/network_transformer_vit.py','network_transformer_vit.py'); urlretrieve(base+'LICENSE','LICENSE')"

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/huggingface/diffusers/tar.gz/$KONTEXT_DIFFUSERS_REV', '/tmp/kontext.tgz')" \
    && mkdir -p /opt/tianyi/kontext041 \
    && tar xzf /tmp/kontext.tgz -C /opt/tianyi/kontext041 --strip-components=2 "diffusers-$KONTEXT_DIFFUSERS_REV/src/diffusers" \
    && tar xOzf /tmp/kontext.tgz "diffusers-$KONTEXT_DIFFUSERS_REV/LICENSE" > /opt/tianyi/kontext041/LICENSE \
    && rm /tmp/kontext.tgz /tmp/model-sources.env

ARG SPATIALEDIT_REVISION=8b0b3519e88a7f91213f8ad4cf079f8f27f1d91d
COPY spatialedit-a100.patch /tmp/
RUN root=/opt/tianyi/spatialedit && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/EasonXiao-888/SpatialEdit/tar.gz/$SPATIALEDIT_REVISION', '/tmp/spatialedit.tgz')" \
    && echo '2d96e8318970d59bd70977444f42e40824a097fbf026dd870860e7a682fd5cf7  /tmp/spatialedit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/spatialedit.tgz -C "$root" --strip-components=1 --wildcards '*/License' '*/src' '*/configs/spatialedit_base_config.py' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/spatialedit-a100.patch \
    && sed -i -e 's/device_type="cuda"/device_type="npu"/g' \
        -e 's/print("handle with nan\/inf data")/raise FloatingPointError("DiT output")/g' \
        -e 's/AutoProcessor.from_pretrained(text_encoder_ckpt)/AutoProcessor.from_pretrained(text_encoder_ckpt,local_files_only=True)/' \
        "$root/src/models/common/diffusion/pipelines/pipeline.py" \
    && sed -i "s/amp.autocast(dtype=torch.bfloat16)/torch.autocast(device_type='npu',dtype=torch.bfloat16)/g" "$root/src/models/mmdit/vae/wanvae.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" loguru==0.7.3 tokenizers==0.22.1 huggingface-hub==0.36.0 \
    && rm /tmp/spatialedit.tgz /tmp/spatialedit-a100.patch

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/fashn-vton && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/fashn-AI/fashn-vton-1.5/tar.gz/$FASHN_VTON_REVISION', '/tmp/fashn.tgz'); urlretrieve('https://raw.githubusercontent.com/NVlabs/SegFormer/$SEGFORMER_LICENSE_REVISION/LICENSE', '$root/SegFormer-LICENSE')" \
    && tar xzf /tmp/fashn.tgz -C "$root" --strip-components=1 --wildcards '*/src/fashn_vton' '*/LICENSE' \
    && sed -i -e 's/self.device.type == "cuda" and torch.cuda.is_bf16_supported()/self.device.type == "npu"/' \
        -e 's/load_checkpoint(model_path, device=str(self.device))/load_checkpoint(model_path, device="cpu")/' \
        -e 's/images = torch.randn(/images = self.initial_noise(/' "$root/src/fashn_vton/pipeline.py" \
    && sed -i -e '/^def rope(/a\    device = pos.device\n    pos = pos.cpu()' \
        -e 's/return out.float()$/return out.float().to(device)/' "$root/src/fashn_vton/tryon_mmdit.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" onnxruntime==1.23.2 fashn-human-parser==0.1.1 loguru==0.7.3 \
    && rm /tmp/fashn.tgz /tmp/model-sources.env

COPY cinescale.patch /tmp/
RUN root=/opt/tianyi/cinescale && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Eyeline-Labs/CineScale/tar.gz/01d0dcb91c6acc300714878f3d02d3d3cc83485b', '/tmp/cinescale.tgz')" \
    && echo 'c538d5851b1b9f9a85b211ad264b16b42260c3beffd2229626a15de3b5b3d464  /tmp/cinescale.tgz' | sha256sum -c - \
    && tar xzf /tmp/cinescale.tgz -C "$root" --strip-components=1 --wildcards '*/diffsynth' '*/LICENSE' \
    && patch -d "$root" -p0 < /tmp/cinescale.patch \
    && rm /tmp/cinescale.tgz /tmp/cinescale.patch

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/mapanything/dinov2 && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/dinov2/tar.gz/$MAPANYTHING_DINO_REVISION', '/tmp/dinov2.tgz')" \
    && echo 'c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b  /tmp/dinov2.tgz' | sha256sum -c - \
    && tar xzf /tmp/dinov2.tgz -C "$root" --strip-components=1 --wildcards '*/dinov2' '*/hubconf.py' '*/LICENSE' \
    && rm /tmp/dinov2.tgz /tmp/model-sources.env

RUN python -m pip install --no-cache-dir --no-deps --target /opt/peft019 \
        peft==0.19.1 regex==2025.11.3 typer==0.20.0 anyio==4.11.0

COPY ascend910b/gguf-shifts.patch /tmp/
RUN cd /opt/comfy/gguf_nodes \
    && sed -i 's/\r$//' dequant.py \
    && patch -p1 < /tmp/gguf-shifts.patch \
    && rm /tmp/gguf-shifts.patch

# Detection and recognition use ONNX. Skip the optional 3D mesh extension.
RUN python -m pip install --no-cache-dir --no-deps --target /opt/insightface easydict==1.13 prettytable==3.10.2 onnx==1.17.0 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://files.pythonhosted.org/packages/source/i/insightface/insightface-0.7.3.tar.gz', '/tmp/insightface.tgz')" \
    && echo 'f191f719612ebb37018f41936814500544cd0f86e6fcd676c023f354c668ddf7  /tmp/insightface.tgz' | sha256sum -c - \
    && tar xzf /tmp/insightface.tgz -C /opt/insightface --strip-components=1 insightface-0.7.3/insightface \
    && sed -i '/mask_renderer/d' /opt/insightface/insightface/app/__init__.py \
    && rm /tmp/insightface.tgz

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/arc2face \
        diffusers==0.29.2 transformers==4.36.0 tokenizers==0.15.2 peft==0.8.2 \
        onnxruntime==1.19.2 huggingface_hub==0.36.2 accelerate==1.10.1 facexlib==0.3.0 filterpy==1.4.5 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/foivospar/Arc2Face/tar.gz/8f3acd701d17fda7fde4c9f1d170fc88fecbe9ad', '/tmp/arc2face.tgz')" \
    && echo '07f66f90d1ecc6f500a77f7113fe42e11fcea2bcf16c99e8885d5ed31aa5216d  /tmp/arc2face.tgz' | sha256sum -c - \
    && tar xzf /tmp/arc2face.tgz -C /opt/tianyi/arc2face --strip-components=1 --wildcards '*/LICENSE' '*/arc2face' \
    && rm /tmp/arc2face.tgz

COPY --from=philox /opt/tianyi/rudalle /opt/tianyi/rudalle
COPY ascend910b/rudalle.patch model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/rudalle \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        more-itertools==8.12.0 PyWavelets==1.8.0 taming-transformers==0.0.1 click==8.1.8 \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/ai-forever/ru-dalle/tar.gz/$RUDALLE_REVISION', '/tmp/rudalle.tgz')" \
    && echo '51fc227ef7b2feb8803d6f71d3f6348d1a5b328d1decbe185b1a6780de76e6f2  /tmp/rudalle.tgz' | sha256sum -c - \
    && tar xzf /tmp/rudalle.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE.txt' '*/rudalle' \
    && sed -i '1d;5,$d' "$root/rudalle/__init__.py" \
    && patch -d "$root" -p1 --fuzz=0 < /tmp/rudalle.patch \
    && rm -f /tmp/model-sources.env /tmp/rudalle.tgz /tmp/rudalle.patch

COPY model-sources.env vec2face-inference.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/vec2face && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/HaiyuWu/Vec2Face/tar.gz/$VEC2FACE_REVISION', '/tmp/vec2face.tgz')" \
    && echo '883f065ec6f521e76e6810f0f7572c26ac0f41433464d0ef283180f81f76c50a  /tmp/vec2face.tgz' | sha256sum -c - \
    && tar xzf /tmp/vec2face.tgz -C "$root" --strip-components=1 \
        "Vec2Face-$VEC2FACE_REVISION/pixel_generator/vec2face/model_vec2face.py" \
        "Vec2Face-$VEC2FACE_REVISION/pixel_generator/vec2face/im_decoder.py" \
        "Vec2Face-$VEC2FACE_REVISION/configs/vec2face/vqgan.yaml" "Vec2Face-$VEC2FACE_REVISION/LICENSE" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/vec2face-inference.patch \
    && sed -i 's/torch.cuda.amp.autocast(enabled=False)/torch.no_grad()/;s/torch.rand(bsz, seq_len/self.mask_uniform(bsz, seq_len/' "$root/pixel_generator/vec2face/model_vec2face.py" \
    && rm /tmp/model-sources.env /tmp/vec2face-inference.patch /tmp/vec2face.tgz

# DSINE fetches its licensed source at runtime. Its checkpoint already includes the encoder.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/dsine geffnet==1.0.2 \
    && sed -i 's/in_chans=in_chans, pretrained=pretrained/in_chans=in_chans, pretrained=False/' /opt/tianyi/dsine/geffnet/model_factory.py

# PoseLib 2.0.2 requires the NumPy 1.x ABI from /opt/sd15.
ARG VGGSFM_REVISION=e1d9d2eb2b3575525792206fb94b2c749c58dc50
ARG VGGSFM_LIGHTGLUE_REVISION=eb42fee2d71449efb0aa5c10549752b5d75384d8
COPY vggsfm-inference.patch ascend910b/vggsfm.patch /tmp/
RUN root=/opt/tianyi/vggsfm \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/facebookresearch/vggsfm/tar.gz/$VGGSFM_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards \
            '*/LICENSE.txt' '*/cfgs/demo.yaml' '*/vggsfm' '*/minipytorch3d' \
    && mkdir -p "$root/lightglue-source" \
    && curl -fsSL "https://codeload.github.com/jytime/LightGlue/tar.gz/$VGGSFM_LIGHTGLUE_REVISION" \
        | tar -xz -C "$root/lightglue-source" --strip-components=1 --wildcards '*/LICENSE' '*/lightglue' \
    && ln -s lightglue-source/lightglue "$root/lightglue" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vggsfm-inference.patch \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vggsfm.patch \
    && rm /tmp/vggsfm-inference.patch /tmp/vggsfm.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        hydra-core==1.3.2 poselib==2.0.2 pyceres==2.3 pycolmap==3.10.0 h5py==3.13.0

# CADBench scores scripts with Blender 4.0.2.
RUN curl -fsSL --retry 3 https://download.blender.org/release/Blender4.0/blender-4.0.2-linux-x64.tar.xz -o /tmp/blender.tar.xz \
    && echo '5583a5588736da8858c522ef17fff5d73be59c47a6fe91ad29c6f3263e22086a  /tmp/blender.tar.xz' | sha256sum -c - \
    && mkdir /opt/blender-4.0.2 \
    && tar -xJf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender-4.0.2 \
    && rm /tmp/blender.tar.xz \
    && /opt/blender-4.0.2/blender --version

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/lamp \
    transformers==4.56.2 tokenizers==0.22.1

ARG BRICKGPT_REVISION=da01aab83f646a700e2270b66b4c00180523448b
COPY brickgpt-inference.patch /tmp/brickgpt-inference.patch
RUN root=/opt/tianyi/brickgpt \
    && source="BrickGPT-$BRICKGPT_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/AvaLovelace1/BrickGPT/tar.gz/$BRICKGPT_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/src/brickgpt" "$source/LICENSE" \
    && patch -p1 --fuzz=0 -d "$root/src" < /tmp/brickgpt-inference.patch \
    && rm /tmp/brickgpt-inference.patch

ARG ARM_NSS_REVISION=cd738f23af990c53260e2b3aeb104bc091541e96
COPY arm-nss-optional-imports.patch /tmp/arm-nss-optional-imports.patch
COPY ascend910b/arm-nss.patch /tmp/arm-nss.patch
RUN root=/opt/tianyi/arm-nss && mkdir -p "$root" \
    && source="neural-graphics-model-gym-$ARM_NSS_REVISION" \
    && curl -fsSL "https://codeload.github.com/arm/neural-graphics-model-gym/tar.gz/$ARM_NSS_REVISION" -o /tmp/arm-nss.tgz \
    && tar -xzf /tmp/arm-nss.tgz -C "$root" --strip-components=2 "$source/src/ng_model_gym" \
    && tar -xOzf /tmp/arm-nss.tgz "$source/LICENSE.md" > "$root/LICENSE.md" \
    && tar -xzf /tmp/arm-nss.tgz -C "$root" --strip-components=1 "$source/LICENSES" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/arm-nss-optional-imports.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/arm-nss.patch \
    && rm /tmp/arm-nss.tgz /tmp/arm-nss-optional-imports.patch /tmp/arm-nss.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        GPUtil==1.4.0 rich==13.9.3 markdown-it-py==3.0.0 mdurl==0.1.2 pygments==2.19.2 \
        lightning-utilities==0.15.2 torchmetrics==1.8.2 torcheval==0.0.7 \
        pydantic==2.12.5 pydantic-core==2.41.5 memory-profiler==0.61.0 click==8.2.1 joblib==1.6.0

COPY model-sources.env vincie-a100.patch ascend910b/vincie.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/vincie && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/ByteDance-Seed/VINCIE/tar.gz/$VINCIE_REVISION" -o /tmp/vincie.tar.gz \
    && tar -xzf /tmp/vincie.tar.gz -C "$root" --strip-components=1 --wildcards \
        '*/generate.py' '*/configs' '*/common' '*/models' '*/data' '*/LICENSE' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vincie-a100.patch \
    && sed -i 's/[[:space:]]*$//' "$root/generate.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vincie.patch \
    && sed -i "s|__inherit__: models/|__inherit__: $root/models/|" "$root/configs/generate.yaml" \
    && rm /tmp/vincie.tar.gz /tmp/vincie-a100.patch /tmp/vincie.patch /tmp/model-sources.env \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        beartype==0.19.0 deepdiff==8.4.2 orderly-set==5.3.0 tabulate==0.9.0 tiktoken==0.9.0 \
        transformers-stream-generator==0.0.5 rotary-embedding-torch==0.8.6

COPY model-sources.env ascend910b/omnigen2.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/omnigen2 && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/VectorSpaceLab/OmniGen2/tar.gz/$UMO_OMNIGEN2_REVISION" \
        | tar -xz --strip-components=1 --wildcards -C "$root" '*/omnigen2' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/omnigen2.patch \
    && rm /tmp/model-sources.env /tmp/omnigen2.patch

COPY model-sources.env deepgen-image-edit.patch ascend910b/deepgen.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/deepgen && mkdir -p "$root" \
    && url="https://huggingface.co/deepgenteam/DeepGen-1.0-diffusers/resolve/$DEEPGEN_PIPELINE_REVISION" \
    && curl -fsSL "$url/deepgen_pipeline.py" -o "$root/deepgen_pipeline.py" \
    && curl -fsSL "$url/README.md" -o "$root/UPSTREAM.md" \
    && cp /usr/share/common-licenses/Apache-2.0 "$root/LICENSE" \
    && patch -d "$root" -p1 < /tmp/deepgen-image-edit.patch \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/deepgen.patch \
    && rm /tmp/model-sources.env /tmp/deepgen-image-edit.patch /tmp/deepgen.patch

ARG MAGICQUILL_REVISION=8958300027238b259cfcabbc8aa38793d7c4ac47
COPY ascend910b/magicquill.patch /tmp/
RUN root=/opt/tianyi/magicquill && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/magic-quill/MagicQuill/tar.gz/$MAGICQUILL_REVISION" \
        | tar -xz --strip-components=1 -C "$root" --wildcards '*/MagicQuill' '*/LICENSE' \
            --exclude='*/LLaVA' --exclude='*/llava_new.py' \
    && ln -s /workspace/tianyi/models/magicquill/progress.py "$root/gradio.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/magicquill.patch \
    && rm /tmp/magicquill.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" webcolors==1.13

ARG LEFFA_REVISION=05a259104b6927607776c7edb3e86b75406f20aa
ARG LEFFA_DETECTRON2_REVISION=1e3e13bbf607b54f62205c4c33922521822fb298
COPY ascend910b/leffa.patch /tmp/
RUN root=/opt/tianyi/leffa && mkdir -p "$root" "$root/pose" \
    && source="Leffa-$LEFFA_REVISION" \
    && curl -fsSL "https://codeload.github.com/franciszzj/Leffa/tar.gz/$LEFFA_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/LICENSE" "$source/leffa" "$source/leffa_utils" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/leffa.patch \
    && rm /tmp/leffa.patch \
    && source="detectron2-$LEFFA_DETECTRON2_REVISION" \
    && curl -fsSL "https://codeload.github.com/facebookresearch/detectron2/tar.gz/$LEFFA_DETECTRON2_REVISION" \
        | tar xz -C "$root/pose" --strip-components=1 "$source/LICENSE" "$source/detectron2" \
            "$source/projects/DensePose/densepose" "$source/projects/DeepLab/deeplab" \
            "$source/projects/PointRend/point_rend" "$source/projects/Panoptic-DeepLab/panoptic_deeplab" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/pose" \
        fvcore==0.1.5.post20221221 iopath==0.1.10 portalocker==2.10.1 cloudpickle==3.1.2 \
        hydra-core==1.3.2 omegaconf==2.3.1 pycocotools==2.0.10 tabulate==0.9.0 \
        termcolor==2.5.0 yacs==0.1.8 accelerate==0.23.0 peft==0.5.0

ARG TRYOFFANYONE_REVISION=e3c78b529f659106d37b66237bc5acd9832206a9
COPY tryoffanyone-local-checkpoints.patch ascend910b/tryoffanyone.patch /tmp/
RUN root=/opt/tianyi/tryoffanyone && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/ixarchakos/try-off-anyone/tar.gz/$TRYOFFANYONE_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/README.md' '*/config.py' '*/src/model' '*/src/preprocessing.py' \
    && patch --ignore-whitespace --fuzz=0 -p1 -d "$root" < /tmp/tryoffanyone-local-checkpoints.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/tryoffanyone.patch \
    && rm /tmp/tryoffanyone-local-checkpoints.patch /tmp/tryoffanyone.patch

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/hairfastgan addict==2.4.0 dlib-bin==19.24.6 dill==0.3.6
ARG HAIRFASTGAN_REVISION=49e98019c9243d1991c19d45764fc3340a498de2
ARG HAIRFAST_CLIP_REVISION=a1d071733d7111c9c014f024669f959182114e33
COPY ascend910b/hairfastgan.patch ascend910b/hairfastgan_abn.py /tmp/
RUN root=/opt/tianyi/hairfastgan && src="HairFastGAN-$HAIRFASTGAN_REVISION" \
    && curl -fsSL "https://codeload.github.com/AIRI-Institute/HairFastGAN/tar.gz/$HAIRFASTGAN_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$src/LICENSE" "$src/hair_swap.py" "$src/models" "$src/utils" "$src/losses" "$src/datasets" \
    && curl -fsSL "https://codeload.github.com/openai/CLIP/tar.gz/$HAIRFAST_CLIP_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --transform='s,/LICENSE$,/clip/LICENSE,' "CLIP-$HAIRFAST_CLIP_REVISION/clip" "CLIP-$HAIRFAST_CLIP_REVISION/LICENSE" \
    && patch --ignore-whitespace --fuzz=0 -p1 -d "$root" < /tmp/hairfastgan.patch \
    && cp /tmp/hairfastgan_abn.py "$root/models/face_parsing/modules/functions.py" \
    && cp /tmp/hairfastgan_abn.py "$root/models/CtrlHair/external_code/face_parsing/modules/functions.py" \
    && rm /tmp/hairfastgan.patch /tmp/hairfastgan_abn.py

ARG WAN_ALPHA_REVISION=58044108cd4b9896c41d6149f0f2e7195feec166
COPY wan22-lazy-device.patch wan-alpha-merged-dit.patch ascend910b/wan-alpha.patch /tmp/
RUN root=/opt/tianyi/wan-alpha-v1 && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/WeChatCV/Wan-Alpha/tar.gz/$WAN_ALPHA_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --transform='s,/Wan-Alpha_v1.0/,/,' --wildcards '*/LICENSE' '*/Wan-Alpha_v1.0/wan' \
    && patch -d "$root" --fuzz=0 -p1 < /tmp/wan22-lazy-device.patch \
    && patch -d "$root" --fuzz=0 -p1 < /tmp/wan-alpha-merged-dit.patch \
    && patch -d "$root" --fuzz=0 --ignore-whitespace -p1 < /tmp/wan-alpha.patch \
    && rm /tmp/wan22-lazy-device.patch /tmp/wan-alpha-merged-dit.patch /tmp/wan-alpha.patch

COPY video-sources.env /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/fastwan && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/hao-ai-lab/FastVideo/tar.gz/$FASTWAN_FULL_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/LICENSE' \
            '*/fastvideo/models/schedulers/base.py' '*/fastvideo/models/schedulers/scheduling_flow_unipc_multistep.py' \
    && rm /tmp/video-sources.env

COPY f-lite.env /tmp/
RUN . /tmp/f-lite.env && root=/opt/tianyi/f-lite && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/fal-ai/f-lite/tar.gz/$F_LITE_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/f_lite' \
    && rm /tmp/f-lite.env

RUN . /opt/tianyi/model-sources.env && root=/opt/tianyi/kolors && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/Kwai-Kolors/Kolors/tar.gz/$KOLORS_REV" \
        | tar -xz -C "$root" --strip-components=1 "Kolors-$KOLORS_REV/LICENSE" "Kolors-$KOLORS_REV/kolors" \
    && sed -i '/^@torch.jit.script$/d' "$root/kolors/models/modeling_chatglm.py" \
    && ln -s /opt/flux/sentencepiece /opt/flux/sentencepiece-0.2.1.dist-info "$root/" \
    && sed -i -e "s/\.to('cuda')/.to('npu:0')/g" "$root/kolors/pipelines/pipeline_stable_diffusion_xl_chatglm_256_inpainting.py" \
    && sed -i -e "s/\.to('cuda')/.to('npu:0')/g" -e 's/torch\.cuda\.empty_cache/torch.npu.empty_cache/g' \
        -e 's/cuda:{gpu_id}/npu:{gpu_id}/g' "$root/kolors/pipelines/pipeline_stable_diffusion_xl_chatglm_256_ipadapter_FaceID.py"

ARG CONTENTV_REVISION=8ad3ca206e4c9f0a29885de87476ce190a6c746d
RUN root=/opt/tianyi/contentv && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/bytedance/ContentV/tar.gz/$CONTENTV_REVISION" \
        | tar -xz -C "$root" --strip-components=1 \
          "ContentV-$CONTENTV_REVISION/contentv_pipeline.py" "ContentV-$CONTENTV_REVISION/contentv_transformer.py" \
          "ContentV-$CONTENTV_REVISION/LICENSE.txt" "ContentV-$CONTENTV_REVISION/Notice"

ARG NAVA_REVISION=168117080cd5a5142b94c2cea9dc4719bc5c27ca
COPY nava-a100.patch /tmp/
RUN root=/opt/tianyi/nava && mkdir -p "$root" \
    && source="NAVA-$NAVA_REVISION" \
    && curl -fsSL "https://codeload.github.com/ernie-research/NAVA/tar.gz/$NAVA_REVISION" -o /tmp/nava.tgz \
    && tar -xzf /tmp/nava.tgz -C "$root" --strip-components=1 \
        "$source/inference_nava.py" "$source/nava_src" "$source/NAVA_FP8" "$source/pe_src" \
        "$source/README.md" "$source/pyproject.toml" \
    && patch --fuzz=0 -p1 -d "$root" -i /tmp/nava-a100.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        --index-url https://download.pytorch.org/whl/cpu torchaudio==2.11.0+cpu \
    && rm /tmp/nava.tgz /tmp/nava-a100.patch

COPY ascend910b/nava.patch /tmp/
RUN cd /opt/tianyi/nava \
    && sed -i -e 's/\bcuda\b/npu/g' -e 's/\.is_cuda/\.is_npu/g' \
        inference_nava.py nava_src/model_nava.py nava_src/pipeline_nava.py nava_src/utils/common.py \
        nava_src/models/nava/modules/model_mm.py nava_src/models/nava/modules/t5.py \
        nava_src/models/nava/modules/vae2_2.py nava_src/models/nava/utils/fm_solvers_unipc.py \
    && patch -l --fuzz=0 -p1 -i /tmp/nava.patch && rm /tmp/nava.patch

ARG INFINITEYOU_REVISION=aaa6ea5f75ba2ff58b9025fa7df45e4a139ed717
COPY infiniteyou-a100.patch ascend910b/infiniteyou.patch /tmp/
RUN root=/opt/tianyi/infiniteyou && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/bytedance/InfiniteYou/tar.gz/$INFINITEYOU_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/pipelines' '*/assets/examples/man.jpg' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/infiniteyou-a100.patch \
    && sed -i 's/\bcuda\b/npu/g' "$root"/pipelines/pipeline_*.py \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/infiniteyou.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        accelerate==1.6.0 diffusers==0.31.0 huggingface-hub==0.28.1 facexlib==0.3.0 filterpy==1.4.5 \
        peft==0.14.0 tokenizers==0.21.0 transformers==4.48.0 \
    && rm /tmp/infiniteyou-a100.patch /tmp/infiniteyou.patch

ARG XVERSE_REVISION=65e2581aac0faffe4607881a10cc486186f6499d
COPY ascend910b/xverse.patch /tmp/
RUN root=/opt/tianyi/xverse \
    && mkdir -p "$root" \
    && source="XVerse-$XVERSE_REVISION" \
    && curl -fsSL "https://codeload.github.com/bytedance/XVerse/tar.gz/$XVERSE_REVISION" -o /tmp/xverse.tgz \
    && tar -xzf /tmp/xverse.tgz -C "$root" --strip-components=1 \
        "$source/src" "$source/LICENCE" "$source/inference_single_sample.py" \
        "$source/train/config/XVerse_config_demo.yaml" \
    && cd "$root" \
    && sed -i -e '/^import gradio as gr$/d' -e '/^from eval.tools.face_id import FaceID$/d' \
        -e '/^from eval.tools.florence_sam import ObjectDetector$/d' inference_single_sample.py \
    && sed -i 's/\bcuda\b/npu/g' inference_single_sample.py src/flux/condition.py src/flux/generate.py \
        src/flux/pipeline_tools.py src/flux/transformer.py src/utils/gpu_momory_utils.py \
    && patch -l --fuzz=0 -p1 < /tmp/xverse.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        diffusers==0.32.2 peft==0.14.0 webdataset==0.2.111 braceexpand==0.1.7 \
    && rm /tmp/xverse.tgz /tmp/xverse.patch

COPY human3r-inference.patch ascend910b/human3r.patch /tmp/
RUN . /opt/tianyi/model-sources.env \
    && root=/opt/tianyi/human3r && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/fanegg/Human3R/tar.gz/$HUMAN3R_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src' '*/demo.py' '*/add_ckpt_path.py' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/human3r-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/human3r.patch \
    && ln -s /opt/tianyi/mapanything/dinov2 "$root/dinov2" \
    && cd "$root/src" \
    && sed -i 's/device_type="cuda"/device_type="npu"/g' croco/models/blocks.py dust3r/blocks.py \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g' dust3r/inference.py dust3r/heads/dpt_head.py dust3r/heads/linear_head.py \
    && python -m pip install --no-cache-dir --no-deps smplx==0.1.28 \
    && rm /tmp/human3r-inference.patch /tmp/human3r.patch

ARG MAST3R_REVISION=f5209afc300cec36239a7ac992263f36847bbba0
ARG MAST3R_DUST3R_REVISION=3cc8c88c413bb9e34c41db0e0eef99c2ee010b12
ARG MAST3R_CROCO_REVISION=d7de0705845239092414480bd829228723bf20de
RUN root=/opt/tianyi/mast3r \
    && mkdir -p "$root/dust3r/croco" \
    && curl -fsSL "https://codeload.github.com/naver/mast3r/tar.gz/$MAST3R_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/mast3r' '*/LICENSE' '*/NOTICE' '*/CHECKPOINTS_NOTICE' \
    && curl -fsSL "https://codeload.github.com/naver/dust3r/tar.gz/$MAST3R_DUST3R_REVISION" \
        | tar -xz -C "$root/dust3r" --strip-components=1 --wildcards '*/dust3r' '*/LICENSE' '*/NOTICE' \
    && curl -fsSL "https://codeload.github.com/naver/croco/tar.gz/$MAST3R_CROCO_REVISION" \
        | tar -xz -C "$root/dust3r/croco" --strip-components=1 --wildcards '*/models' '*/LICENSE' '*/NOTICE' \
    && cd "$root" \
    && sed -i 's/torch\.cuda\.amp/torch.npu.amp/g' dust3r/dust3r/inference.py dust3r/dust3r/model.py \
    && sed -i "s/startswith('cuda')/startswith(('cuda', 'npu'))/g" mast3r/fast_nn.py

ARG SELF_FORCING_REVISION=33593df3e81fa3ec10239271dd2c100facac6de1
COPY self-forcing-a100.patch ascend910b/self-forcing.patch /tmp/
RUN root=/opt/tianyi/self-forcing \
    && mkdir -p "$root" \
    && source="Self-Forcing-$SELF_FORCING_REVISION" \
    && curl -fsSL "https://codeload.github.com/guandeh17/Self-Forcing/tar.gz/$SELF_FORCING_REVISION" -o /tmp/self-forcing.tgz \
    && echo "9c8ea88fccca61b6421035add7605cb3a96a939b384dad7d9a9e5ff32beeae26  /tmp/self-forcing.tgz" | sha256sum -c - \
    && tar -xzf /tmp/self-forcing.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/inference.py" "$source/configs" "$source/model" "$source/pipeline" "$source/utils" "$source/wan" \
    && patch --fuzz=0 -p1 -d "$root" -i /tmp/self-forcing-a100.patch \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/self-forcing.patch \
    && echo 'from .causal_inference import CausalInferencePipeline' > "$root/pipeline/__init__.py" \
    && : > "$root/wan/__init__.py" \
    && rm /tmp/self-forcing.tgz /tmp/self-forcing-a100.patch /tmp/self-forcing.patch

COPY video-sources.env ascend910b/phymotion.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/phymotion && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/h6kplus/PhyMotion/tar.gz/$PHYMOTION_REVISION" -o /tmp/phymotion.tgz \
    && echo "d517fc2c3aeb39b7ac679cb010a656b8225f1d3e600ba0a7909479ca300ca7df  /tmp/phymotion.tgz" | sha256sum -c - \
    && tar -xzf /tmp/phymotion.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/scripts/inference_wan.py' '*/pipeline' '*/utils' '*/wan' \
    && cd "$root" \
    && sed -i 's/import torch\.cuda\.amp as amp/from torch_npu.npu import amp/; s/torch\.cuda\./torch.npu./g; s/cuda:/npu:/g' \
        pipeline/causal_inference.py pipeline/scene_causal_inference.py scripts/inference_wan.py \
        utils/distributed.py utils/memory.py utils/misc.py utils/wan_wrapper.py wan/distributed/xdit_context_parallel.py \
        wan/image2video.py wan/modules/clip.py wan/modules/t5.py wan/modules/vae.py wan/text2video.py \
    && patch -l --fuzz=0 -p1 -i /tmp/phymotion.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        transformers==4.45.2 tokenizers==0.20.3 peft==0.10.0 diffusers==0.33.1 \
        huggingface-hub==0.29.1 accelerate==1.4.0 easydict==1.13 \
    && rm /tmp/phymotion.tgz /tmp/phymotion.patch /tmp/video-sources.env

ARG KAIROS_REVISION=1bd040c44c6d6b0b651f7060edadc4ecb963167a
COPY kairos/native-inference.patch ascend910b/kairos.patch /tmp/
RUN root=/opt/tianyi/kairos && mkdir -p "$root" \
    && source="kairos-$KAIROS_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/DAXIAORobotics/kairos/tar.gz/$KAIROS_REVISION" -o /tmp/kairos.tgz \
    && echo "5fc1e72394eef22bdb6d8fede5e365dec0d56d2a5c03bab2a3a00dc6d31b4c3e  /tmp/kairos.tgz" | sha256sum -c - \
    && tar -xzf /tmp/kairos.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/kairos" "$source/examples/example_t2v_480P.json" \
    && patch --fuzz=0 -p1 -d "$root" -i /tmp/native-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/kairos.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        mmengine==0.10.7 addict==2.4.0 yapf==0.43.0 platformdirs==4.11.11 tomli==2.4.1 \
        termcolor==3.1.0 rich==14.3.3 markdown-it-py==4.0.0 mdurl==0.1.2 \
    && rm /tmp/kairos.tgz /tmp/native-inference.patch /tmp/kairos.patch

COPY ascend910b/kairos-dmd.patch /tmp/
RUN root=/opt/tianyi/kairos-dmd && mkdir -p "$root" \
    && cp -a /opt/tianyi/kairos/kairos "$root/" \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/kairos-dmd.patch \
    && rm /tmp/kairos-dmd.patch

COPY comfy-edit-plugins.env /tmp/
RUN . /tmp/comfy-edit-plugins.env \
    && src="https://raw.githubusercontent.com/YarvixPA/ComfyUI-YarvixPA/$FLUX_KV_REVISION" \
    && curl -fsSL --retry 3 "$src/nodes/Flux/KV%20Cache/flux_kv_cache_gguf.py" -o /opt/comfy/flux_kv_cache_gguf.py \
    && curl -fsSL --retry 3 "$src/LICENSE" -o /opt/comfy/flux-kv-LICENSE \
    && echo '37cc5d544e1144c108545c05a44a52997e108af56ba7f7428901a18fea7eeb14  /opt/comfy/flux_kv_cache_gguf.py' | sha256sum -c - \
    && echo 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  /opt/comfy/flux-kv-LICENSE' | sha256sum -c - \
    && rm /tmp/comfy-edit-plugins.env

ARG RES4LYF_REV=56e44755d866c87ff9cb4b6608c8e42155db6ecc
COPY ascend910b/res4lyf.patch /tmp/
RUN root=/opt/comfy/RES4LYF && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ClownsharkBatwing/RES4LYF/tar.gz/$RES4LYF_REV" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*.py' '*/LICENSE' '*/web/js/res4lyf.default.json' \
    && rm "$root/__init__.py" "$root/beta/__init__.py" \
    && sed -i 's/\r$//' "$root"/beta/*.py "$root"/res4lyf.py \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/res4lyf.patch \
    && rm /tmp/res4lyf.patch

ARG INT8_FAST_REV=48a88b2fde88e986c6444fa1f51589b6089d04f3
COPY ascend910b/int8-fast.patch /tmp/
RUN root=/opt/comfy/int8fast && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/BobJohnson24/ComfyUI-INT8-Fast/tar.gz/$INT8_FAST_REV" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/convrot.py' '*/int8_lora.py' '*/int8_quant.py' '*/int8_unet_loader.py' \
    && sed -i 's/\r$//' "$root/int8_quant.py" \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/int8-fast.patch \
    && rm /tmp/int8-fast.patch

ARG OPENPOSE_REV=ed85cd1e25a5ed592f7d8178495b4483de0331bf
ARG DWPOSE_AUX_REV=0cd290477128d42cdc3e76a826a402d866e8c684
RUN root=/opt/tianyi/annotators-openpose && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/lllyasviel/ControlNet/tar.gz/$OPENPOSE_REV" -o /tmp/openpose.tgz \
    && echo '7444581d6ad4dae7a9259836bc030e30a89a0c272668b7d10c927d904c64516f  /tmp/openpose.tgz' | sha256sum -c - \
    && tar -xzf /tmp/openpose.tgz -C "$root" --strip-components=1 \
        "ControlNet-$OPENPOSE_REV/LICENSE" "ControlNet-$OPENPOSE_REV/annotator/openpose/LICENSE" \
        "ControlNet-$OPENPOSE_REV/annotator/openpose/body.py" "ControlNet-$OPENPOSE_REV/annotator/openpose/model.py" \
        "ControlNet-$OPENPOSE_REV/annotator/openpose/util.py" \
    && touch "$root/annotator/__init__.py" "$root/annotator/openpose/__init__.py" \
    && root=/opt/tianyi/davis-pose && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Fannovel16/comfyui_controlnet_aux/tar.gz/$DWPOSE_AUX_REV" -o /tmp/dwpose.tgz \
    && echo '7f562506752443486551ba1d2467a9900baa224c6e0de790f665090326fcf1d7  /tmp/dwpose.tgz' | sha256sum -c - \
    && tar -xzf /tmp/dwpose.tgz -C "$root" --strip-components=2 \
        "comfyui_controlnet_aux-$DWPOSE_AUX_REV/src/custom_controlnet_aux/__init__.py" \
        "comfyui_controlnet_aux-$DWPOSE_AUX_REV/src/custom_controlnet_aux/util.py" \
        "comfyui_controlnet_aux-$DWPOSE_AUX_REV/src/custom_controlnet_aux/dwpose" \
    && tar -xOf /tmp/dwpose.tgz "comfyui_controlnet_aux-$DWPOSE_AUX_REV/LICENSE.txt" > "$root/LICENSE" \
    && rm /tmp/dwpose.tgz /tmp/openpose.tgz

ARG BFS_IDENTITY_REVISION=5c8c41abbd6ff626bba821f3b2af47df7ed0992e
RUN source="https://raw.githubusercontent.com/alisson-anjos/ComfyUI-BFSNodes/$BFS_IDENTITY_REVISION" \
    && mkdir -p /opt/comfy/BFSIdentityOverlap && cd /opt/comfy/BFSIdentityOverlap \
    && for file in ltx_identity_overlap.py reference_temporal_offset.py LICENSE NOTICE; do \
        curl -fsSL --retry 3 "$source/$file" -o "$file" || exit 1; \
    done \
    && echo 'c24906bdd013697832a9f64bd8cf9e4d307da7517dd1f1aeefe82bf9fa5d84e2  ltx_identity_overlap.py' | sha256sum -c - \
    && echo '0a35dcbbe19c697c47a7669aafccff09e7db183934420499114821992f961297  reference_temporal_offset.py' | sha256sum -c -

ARG INSTANTID_REVISION=2145b67f9607da6234702063692330185f374486
RUN root=/opt/tianyi/instantid && src="InstantID-$INSTANTID_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/instantX-research/InstantID/tar.gz/$INSTANTID_REVISION" -o /tmp/instantid.tgz \
    && echo 'f934f80ad7d792241f0d6e22f83a9a8c1deba2fd47074ceb0d3a4e3ac283c68a  /tmp/instantid.tgz' | sha256sum -c - \
    && tar -xzf /tmp/instantid.tgz -C "$root" --strip-components=1 \
        "$src/LICENSE" "$src/pipeline_stable_diffusion_xl_instantid.py" "$src/ip_adapter" \
    && rm /tmp/instantid.tgz

FROM ascend_env AS ascend_extensions
COPY --from=ascend_pipelines / /

ARG STABLESR_REVISION=398ee9383777e255540ea027a704c8ce1f32145b
COPY stablesr-turbo.patch /tmp/
RUN root=/opt/tianyi/stablesr-turbo && src="StableSR-$STABLESR_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/IceClear/StableSR/tar.gz/$STABLESR_REVISION" -o /tmp/stablesr.tgz \
    && echo '9e50c820b039f3da5a66fb32210226443e36b43c96837c391a906740b9100c02  /tmp/stablesr.tgz' | sha256sum -c - \
    && tar -xzf /tmp/stablesr.tgz -C "$root" --strip-components=1 "$src/LICENSE.txt" "$src/ldm" "$src/basicsr" \
        "$src/scripts/sr_val_ddpm_text_T_vqganfin_old.py" "$src/scripts/wavelet_color_fix.py" \
        "$src/configs/stableSRNew/v2-finetune_text_T_512.yaml" "$src/configs/autoencoder/autoencoder_kl_64x64x4_resi.yaml" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/stablesr-turbo.patch \
    && sed -i '/^from taming.modules.vqvae/d' "$root/ldm/models/autoencoder.py" \
    && sed -i '/^import clip$/d; /^from .transformer_utils import CLIPTextTransformer_M$/d' "$root/ldm/modules/encoders/modules.py" \
    && ln -s /opt/sd15/cv2 /opt/sd15/numpy /opt/sd15/numpy-1.26.4.dist-info /opt/wan/timm "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" open-clip-torch==2.20.0 \
    && touch "$root/scripts/__init__.py" \
    && rm /tmp/stablesr.tgz /tmp/stablesr-turbo.patch

RUN python -m pip install --no-cache-dir --no-deps --target /opt/libreflux \
        accelerate==0.34.2 huggingface-hub==0.25.2 timm==0.9.16 \
    && ln -s /opt/phymotion/deps/transformers /opt/phymotion/deps/transformers-4.45.2.dist-info /opt/libreflux/

ARG VAREDIT_REVISION=31c9868853577c8640a8a348ae3f9d5e1b27d9b7
COPY ascend910b/varedit.patch /tmp/
RUN root=/opt/tianyi/varedit && src="VAREdit-$VAREDIT_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/HiDream-ai/VAREdit/tar.gz/$VAREDIT_REVISION" -o /tmp/varedit.tgz \
    && echo '2032e3cde30357accfbf16cb098fbf5a1ae7783ade0596fb484072d5f1954490  /tmp/varedit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/varedit.tgz -C "$root" --strip-components=1 "$src/LICENSE" "$src/infer.py" "$src/tools/run_infinity.py" \
        "$src/infinity/models" "$src/infinity/utils/dist.py" "$src/infinity/utils/misc.py" "$src/infinity/utils/dynamic_resolution.py" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/varedit.patch \
    && find "$root" -name '*.py' -exec sed -i -e '/^@torch\.compile/d' \
        -e "s/torch\.cuda\.amp\.autocast(/torch.autocast('npu', /g" \
        -e 's/\.cuda(/.npu(/g; s/torch\.cuda\./torch.npu./g' \
        -e "s/'cuda'/'npu'/g" -e 's/"cuda"/"npu"/g' {} + \
    && ln -s /opt/tianyi/infiniteyou/deps/accelerate /opt/tianyi/infiniteyou/deps/accelerate-1.6.0.dist-info "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" pytz==2026.3.post1 \
    && rm /tmp/varedit.patch /tmp/varedit.tgz

ARG LTX_ICEDIT_INSIGHT_REVISION=e54392f735fa7f3e8640fb6fe70bc08c5f5dcf5d
RUN root=/opt/tianyi/ltx-iced-insight && source="LTX2-ICEdit-Insight-$LTX_ICEDIT_INSIGHT_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/joyfoxai/LTX2-ICEdit-Insight/tar.gz/$LTX_ICEDIT_INSIGHT_REVISION" -o /tmp/ltx-iced.tgz \
    && echo '80782c9ddfaaa20de9c0f06e8379ddea1d68043a5ce1daffedcc9ca821a8e258  /tmp/ltx-iced.tgz' | sha256sum -c - \
    && tar -xzf /tmp/ltx-iced.tgz -C "$root" --strip-components=1 \
        "$source/run_pipeline.py" "$source/ltx_vendor" "$source/release/hf/LTX2.3-ICEdit-Insight/LICENSE" \
    && cd "$root" && sed -i -e 's/torch\.cuda\./torch.npu./g' -e 's/torch\.device("cuda"/torch.device("npu"/g' \
        run_pipeline.py ltx_vendor/ltx_core/layer_streaming.py ltx_vendor/ltx_core/loader/fuse_loras.py \
        ltx_vendor/ltx_core/loader/single_gpu_model_builder.py ltx_vendor/ltx_pipelines/utils/blocks.py \
        ltx_vendor/ltx_pipelines/utils/gpu_model.py ltx_vendor/ltx_pipelines/utils/helpers.py \
    && rm /tmp/ltx-iced.tgz

ARG MEMFLOW_REVISION=7ed514771f5add2af7cc60889e8310ce2b70ab1e
COPY memflow-inference.patch ascend910b/memflow.patch ascend910b/wan-causal.patch ascend910b/wan-flow.patch /tmp/
RUN root=/opt/tianyi/memflow && source="MemFlow-$MEMFLOW_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/KlingAIResearch/MemFlow/tar.gz/$MEMFLOW_REVISION" -o /tmp/memflow.tgz \
    && echo '44ea00715a82090f2a1f56ecdf2d2bdec335f187a5dd03d34cbc6eb8e0365963  /tmp/memflow.tgz' | sha256sum -c - \
    && tar -xzf /tmp/memflow.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/inference.py" "$source/model" "$source/pipeline" "$source/utils" "$source/wan" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/memflow-inference.patch \
    && cd "$root" && sed -i 's/torch\.cuda\./torch.npu./g' pipeline/causal_inference.py utils/memory.py utils/misc.py \
    && patch -l --fuzz=0 -p1 < /tmp/memflow.patch \
    && patch -l --fuzz=0 -p1 < /tmp/wan-causal.patch \
    && patch -l --fuzz=0 -p1 < /tmp/wan-flow.patch \
    && rm /tmp/wan-causal.patch /tmp/wan-flow.patch /tmp/memflow.tgz /tmp/memflow.patch /tmp/memflow-inference.patch

ARG HIAR_REVISION=a3d8b5ada470aacca5139384798e666f37f8cab2
COPY ascend910b/hiar.patch ascend910b/wan-causal.patch ascend910b/wan-flow.patch /tmp/
RUN root=/opt/tianyi/hiar && source="HiAR-$HIAR_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Jacky-hate/HiAR/tar.gz/$HIAR_REVISION" -o /tmp/hiar.tgz \
    && echo '1a3576bf94e6f014f88a6b8b693a681e59e495279c2c4de276ace2955046e811  /tmp/hiar.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hiar.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/inference.py" "$source/configs" "$source/model" "$source/pipeline" "$source/utils" "$source/wan" \
    && cd "$root" && sed -i 's/torch\.cuda\./torch.npu./g' pipeline/causal_inference.py utils/memory.py utils/misc.py \
    && patch -l --fuzz=0 -p1 < /tmp/hiar.patch \
    && patch -l --fuzz=0 -p1 < /tmp/wan-causal.patch \
    && patch -l --fuzz=0 -p1 < /tmp/wan-flow.patch \
    && rm /tmp/wan-causal.patch /tmp/wan-flow.patch /tmp/hiar.tgz /tmp/hiar.patch

ARG MAR_REVISION=a89a6d383f64d686dd08f5438a706ef48fe44540
COPY ascend910b/mar.patch /tmp/mar.patch
RUN root=/opt/tianyi/mar/mar_source && mkdir -p "$root" \
    && hf download jadechoghari/mar --revision "$MAR_REVISION" --local-dir "$root" --include \
        __init__.py mar.py vae.py diffusion.py diffusion_utils.py respace.py diffloss.py gaussian_diffusion.py \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/mar.patch \
    && sed -i 's/\.cuda()/.to("npu:0")/g' "$root"/*.py \
    && ln -s /opt/vbench/timm /opt/tianyi/mar/timm \
    && rm -rf "$root/.cache" /tmp/mar.patch

ARG BINDWEAVE_WRAPPER_REVISION=f685ee33acaeebfae08dfb38ec7573138a74f938
COPY bindweave-reference-latents.patch ascend910b/bindweave.patch /tmp/
RUN root=/opt/tianyi/bindweave/WanVideoWrapper && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/kijai/ComfyUI-WanVideoWrapper/tar.gz/$BINDWEAVE_WRAPPER_REVISION', '/tmp/bindweave.tgz')" \
    && echo '19335e055b0fb6473ecca02dee86fc268be33ff9ce2ac4fcc462a0251fea61e4  /tmp/bindweave.tgz' | sha256sum -c - \
    && tar -xzf /tmp/bindweave.tgz --strip-components=1 -C "$root" \
    && patch --fuzz=0 -p1 -d "$root" -i /tmp/bindweave-reference-latents.patch \
    && patch -l --fuzz=0 -p1 -d "$root" -i /tmp/bindweave.patch \
    && truncate -s 0 "$root/__init__.py" \
    && sed -i 's/torch.cuda.reset_peak_memory_stats/torch.npu.reset_peak_memory_stats/g' "$root/nodes_sampler.py" \
    && ln -s /opt/wan/timm /opt/wan/imageio /opt/wan/cv2 /opt/pixart/ftfy /opt/pixart/wcwidth /opt/tianyi/bindweave/ \
    && python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/bindweave blake3==1.0.8 pyloudnorm==0.1.1 \
    && rm /tmp/bindweave.tgz /tmp/bindweave-reference-latents.patch /tmp/bindweave.patch

RUN root=/opt/tianyi/lakonlab && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Lakonik/LakonLab/tar.gz/refs/tags/v0.2.2', '/tmp/lakonlab.tgz')" \
    && echo 'cea8807ff0a91e13338cfa8e53e2ecd9a68d8348a9e655ad3a0deb97b51f38c2  /tmp/lakonlab.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lakonlab.tgz -C "$root" --strip-components=1 --wildcards '*/lakonlab' '*/LICENSE' \
    && sed -i '/^from [.]optimizer import/d' "$root/lakonlab/runner/__init__.py" \
    && ln -s /opt/tianyi/sana/mmcv "$root/mmcv" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        boto3==1.38.46 botocore==1.38.46 jmespath==1.0.1 s3transfer==0.13.0 python-dateutil==2.9.0.post0 six==1.17.0 \
        addict==2.4.0 lpips==0.1.4 platformdirs==4.11.11 tomli==2.4.1 yapf==0.43.0 \
    && rm /tmp/lakonlab.tgz

RUN root=/opt/tianyi/lbm && mkdir -p "$root" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/gojasper/LBM/tar.gz/cafebc46a9ac16dcc61691d289cc4676b5c75380', '/tmp/lbm.tgz')" \
    && echo '9ac818b81c0b99df20aa3464795f11c34d789cab030d76c9eec3a2970fac1bac  /tmp/lbm.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lbm.tgz -C "$root" --strip-components=1 --wildcards '*/src/lbm' '*/LICENCE.txt' \
    && sed -i 's/img_pasted_tensor.cuda()/img_pasted_tensor.to(next(model.parameters()).device)/' "$root/src/lbm/inference/inference.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/src" \
        accelerate==1.4.0 diffusers==0.32.2 einops==0.7.0 lpips==0.1.4 \
        peft==0.9.0 tokenizers==0.19.1 transformers==4.42.3 numpy==1.26.4 \
    && rm /tmp/lbm.tgz

ARG SHOTSTREAM_REVISION=c6a11719ee8ac203ee20afc27056446fe25cef86
COPY shotstream-inference.patch ascend910b/shotstream.patch ascend910b/wan-flow.patch /tmp/
RUN root=/opt/tianyi/shotstream && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/KlingAIResearch/ShotStream/tar.gz/$SHOTSTREAM_REVISION" -o /tmp/shotstream.tgz \
    && echo 'f9edae7886c79761d93381af8e46adac4915b411613e82d45d940d95f371ce09  /tmp/shotstream.tgz' | sha256sum -c - \
    && tar -xzf /tmp/shotstream.tgz -C "$root" --strip-components=1 --wildcards '*/README.md' '*/model' '*/pipeline' '*/utils' '*/wan' \
    && cd "$root" && patch --fuzz=0 -p1 < /tmp/shotstream-inference.patch \
    && sed -i 's/torch\.cuda\./torch.npu./g' pipeline/causal_inference_ar.py utils/misc.py \
    && patch -l --fuzz=0 -p1 < /tmp/shotstream.patch \
    && patch -l --fuzz=0 -p1 < /tmp/wan-flow.patch \
    && rm /tmp/shotstream.tgz /tmp/shotstream-inference.patch /tmp/shotstream.patch /tmp/wan-flow.patch

ARG LIGHTX2V_DISTILL_REVISION=8df528450485ce8eb19c9490d9478c86687078a7
COPY lightx2v-distill-runner.patch ascend910b/lightx2v-distill.patch /tmp/
RUN root=/opt/tianyi/lightx-distill && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ModelTC/LightX2V/tar.gz/$LIGHTX2V_DISTILL_REVISION" -o /tmp/lightx.tgz \
    && echo '0d8ae199fc5416124678ef4672e6afb2bb7fea97f9dc4edab91639f489bf7359  /tmp/lightx.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lightx.tgz -C "$root" --strip-components=1 "LightX2V-$LIGHTX2V_DISTILL_REVISION/lightx2v" "LightX2V-$LIGHTX2V_DISTILL_REVISION/README.md" \
    && cd "$root" && patch --fuzz=0 -p1 < /tmp/lightx2v-distill-runner.patch \
    && sed -i '/from .torch_sdpa import/!d' lightx2v/common/ops/attn/__init__.py \
    && find lightx2v -name '*.py' -exec sed -i 's/torch\.cuda/torch.npu/g; s/\.cuda(/.npu(/g; s/"cuda/"npu/g; s/\x27cuda/\x27npu/g' {} + \
    && patch -l --fuzz=0 -p1 < /tmp/lightx2v-distill.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" loguru==0.7.3 prometheus-client==0.21.1 pyzmq==26.2.1 \
    && rm /tmp/lightx.tgz /tmp/lightx2v-distill-runner.patch /tmp/lightx2v-distill.patch

ARG STREAM_DIFFVSR_REVISION=9d148ee97dfad0c26c4e5fa3368ab39b4feb9bc2
RUN root=/opt/tianyi/stream-diffvsr && mkdir -p "$root" \
    && source="Stream-DiffVSR-$STREAM_DIFFVSR_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/jamichss/Stream-DiffVSR/tar.gz/$STREAM_DIFFVSR_REVISION" -o /tmp/stream-diffvsr.tgz \
    && echo '2c278432dfdc9dd2e6745853aa8ca4bcb5839ee908fd1f42db6cc38e2b90a922  /tmp/stream-diffvsr.tgz' | sha256sum -c - \
    && tar -xzf /tmp/stream-diffvsr.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/pipeline" "$source/scheduler" "$source/temporal_autoencoder" "$source/util" \
    && rm /tmp/stream-diffvsr.tgz

ARG MAKE_IT_ANIMATABLE_REVISION=edbe5b8ddda1cc4b45e54b8ccf383a264591de29
ARG PUPPETEER_REVISION=1c0f9fc6ad209667a0ec5ceac9b59964938a8b51
COPY make-it-animatable-inference.patch /tmp/make-it-animatable-inference.patch
RUN root=/opt/tianyi/make-it-animatable \
    && source="Make-It-Animatable-$MAKE_IT_ANIMATABLE_REVISION" \
    && mkdir -p "$root/puppeteer" \
    && curl -fsSL --retry 3 "https://codeload.github.com/jasongzy/Make-It-Animatable/tar.gz/$MAKE_IT_ANIMATABLE_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/LICENSE" "$source/model.py" "$source/models_ae.py" "$source/util" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/make-it-animatable-inference.patch \
    && curl -fsSL --retry 3 "https://raw.githubusercontent.com/Seed3D/Puppeteer/$PUPPETEER_REVISION/skeleton/utils/eval_utils.py" \
        -o "$root/puppeteer/eval_utils.py" \
    && curl -fsSL --retry 3 "https://raw.githubusercontent.com/Seed3D/Puppeteer/$PUPPETEER_REVISION/LICENSE" -o "$root/puppeteer/LICENSE" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" timm==1.0.12 \
    && rm /tmp/make-it-animatable-inference.patch

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/prunavaed && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://huggingface.co/PrunaAI/PrunaVAED/resolve/$PRUNAVAED_REVISION/patch_diffusers.py" -o "$root/patch_diffusers.py" \
    && echo 'dfac5ca02891f3d7061f54b1410db65d1dfb91e558bee93ca571ee1ed066dbf3  /opt/tianyi/prunavaed/patch_diffusers.py' | sha256sum -c - \
    && curl -fsSL --retry 3 https://raw.githubusercontent.com/Lightricks/LTX-2/c1b4675863c07c59c92e502446cccdaedbe5889c/LICENSE -o "$root/LICENSE" \
    && ln -s /opt/wan/imageio /opt/wan/imageio-*.dist-info "$root/" \
    && rm /tmp/model-sources.env

# Qwen's Python transformer and weight packer run without Nunchaku's CUDA extension.
COPY ascend910b/nunchaku-int4.patch /tmp/
RUN root=/opt/tianyi/nunchaku && mkdir -p "$root" \
    && curl -fsSL --retry 3 https://codeload.github.com/nunchaku-tech/nunchaku/tar.gz/00ba7eaf404a5995d865f8ee1cff1ef0f3562062 \
        | tar -xz --strip-components=1 -C "$root" --exclude='*/__init__.py' --wildcards \
            '*/LICENCE.txt' '*/nunchaku/utils.py' '*/nunchaku/lora/flux/*.py' '*/nunchaku/ops/*.py' \
            '*/nunchaku/models/*.py' \
    && patch -l --fuzz=0 -d "$root/nunchaku" -p1 -i /tmp/nunchaku-int4.patch \
    && rm /tmp/nunchaku-int4.patch

RUN python -m pip install --no-cache-dir --no-deps --target /opt/maxim rdkit==2024.3.2

ARG PUFFIN_REVISION=c6d9ae5e63bc79d5d01554235b7c1d3772c327c8
COPY puffin-understanding.patch /tmp/
RUN root=/opt/tianyi/puffin && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/KangLiao929/Puffin/tar.gz/$PUFFIN_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "Puffin-$PUFFIN_REVISION/Puffin/src" "Puffin-$PUFFIN_REVISION/LICENSE" \
    && mv "$root/Puffin/src" "$root/" && rmdir "$root/Puffin" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/puffin-understanding.patch \
    && ln -s /opt/tianyi/wam/six.py /opt/tianyi/make-it-animatable/timm /opt/tianyi/make-it-animatable/timm-*.dist-info "$root/" \
    && rm /tmp/puffin-understanding.patch

ARG GEOQUERY_REVISION=8439c4ffdf87783c9dbc29329c72df77ab13e01d
ARG GEOQUERY_PYCOLMAP_REVISION=cc7ea4b7301720ac29287dbe450952511b32125e
COPY geoquery-a100.patch ascend910b/geoquery.patch /tmp/
RUN root=/opt/tianyi/geoquery \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Xiaoc7/GeoQuery/tar.gz/$GEOQUERY_REVISION" -o /tmp/geoquery.tgz \
    && tar xzf /tmp/geoquery.tgz -C "$root" --strip-components=1 --wildcards '*/src' '*/examples_geoquery' '*/LICENSE' \
    && curl -fsSL --retry 3 "https://codeload.github.com/nerfstudio-project/gsplat/tar.gz/v1.5.3" -o /tmp/gsplat.tgz \
    && echo '8a24428b8ea2ce7c3e10fcf5aa20e20fe503b8329c96db797f4eab703729aac3  /tmp/gsplat.tgz' | sha256sum -c - \
    && tar xzf /tmp/gsplat.tgz -C "$root" --strip-components=1 --wildcards '*/gsplat/*.py' \
    && tar xOzf /tmp/gsplat.tgz gsplat-1.5.3/LICENSE >"$root/gsplat/LICENSE" \
    && curl -fsSL --retry 3 "https://codeload.github.com/rmbrualla/pycolmap/tar.gz/$GEOQUERY_PYCOLMAP_REVISION" -o /tmp/pycolmap.tgz \
    && tar xzf /tmp/pycolmap.tgz -C "$root" --strip-components=1 --wildcards '*/pycolmap' '*/LICENSE.txt' \
    && mv "$root/LICENSE.txt" "$root/pycolmap/LICENSE.txt" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/geoquery-a100.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/geoquery.patch \
    && rm /tmp/geoquery*.patch /tmp/geoquery.tgz /tmp/gsplat.tgz /tmp/pycolmap.tgz \
    && python -m pip install --no-cache-dir --no-deps --target "$root/python" \
        torchmetrics==1.4.3 lightning-utilities==0.14.0 tyro==0.8.12 tensorly==0.8.1 \
        plyfile==1.1.3 typeguard==2.13.3 shtab==1.7.2 docstring-parser==0.16 \
        rich==13.9.4 markdown-it-py==3.0.0 mdurl==0.1.2 pygments==2.19.2 remotezip==0.12.3 \
    && python -m pip install --no-cache-dir --no-deps --target "$root/train" \
        diffusers==0.25.1 transformers==4.38.0 tokenizers==0.15.2 peft==0.9.0 \
        huggingface-hub==0.25.1 accelerate==0.28.0

# Reuse the pose-only imports and VGGT initialization from the C500 image.
ARG ANYSPLAT_REVISION=5f5e208a7dd57d52e43ea0d553a95eab526e8775
COPY anysplat-muxic500.patch ascend910b/anysplat.patch /tmp/
RUN root=/opt/tianyi/anysplat \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Sage-PhysicalAI/AnySplat/tar.gz/$ANYSPLAT_REVISION" \
        | tar xz -C "$root" --strip-components=1 "AnySplat-$ANYSPLAT_REVISION/src" "AnySplat-$ANYSPLAT_REVISION/LICENSE" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/anysplat-muxic500.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/anysplat.patch \
    && : > "$root/src/dataset/__init__.py" \
    && rm /tmp/anysplat*.patch

ARG SAIL_RECON_REVISION=9045ec5ebe3f5b16af62376ee0782907532b5120
COPY ascend910b/sail-recon.patch /tmp/
RUN root=/opt/tianyi/sail-recon \
    && source="sail-recon-$SAIL_RECON_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/HKUST-SAIL/sail-recon/tar.gz/$SAIL_RECON_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/sailrecon" "$source/LICENSE.txt" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/sail-recon.patch \
    && rm /tmp/sail-recon.patch

COPY video-sources.env ascend910b/lightx2v.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/lightx2v && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ModelTC/LightX2V/tar.gz/$LIGHTX2V_REVISION" -o /tmp/lightx.tgz \
    && echo '3c660b95108d68b8c051cff5ea661d9d2927f3209a97371de034bf9433b58ffb  /tmp/lightx.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lightx.tgz -C "$root" --strip-components=1 \
        "LightX2V-$LIGHTX2V_REVISION/lightx2v" "LightX2V-$LIGHTX2V_REVISION/lightx2v_platform" "LightX2V-$LIGHTX2V_REVISION/LICENSE" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/lightx2v.patch \
    && ln -s /opt/tianyi/lightx-distill/loguru /opt/tianyi/lightx-distill/prometheus_client \
        /opt/tianyi/lightx-distill/zmq /opt/tianyi/lightx-distill/pyzmq.libs "$root/" \
    && rm /tmp/lightx.tgz /tmp/lightx2v.patch /tmp/video-sources.env

COPY ascend910b/hdm.patch /tmp/
RUN root=/opt/tianyi/hdm-xut && mkdir -p "$root" \
    && curl -fsSL --retry 3 https://codeload.github.com/KohakuBlueleaf/HDM/tar.gz/5fef7c4b71fe8386b497176021fe458810fdb7c0 \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/src/hdm' '*/src/xut' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/hdm.patch && rm /tmp/hdm.patch

COPY ascend910b/lumen.patch /tmp/
RUN root=/opt/tianyi/lumen && mkdir -p "$root" \
    && curl -fsSL --retry 3 https://codeload.github.com/Kunbyte-AI/Lumen/tar.gz/e0334509001d99f8e1ebdf7743640c1627e45c7e -o /tmp/lumen.tgz \
    && echo '27e26f4c2148b7c837c167095b4841b079bf99c119772c52bd984b9483a14717  /tmp/lumen.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lumen.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/diffsynth' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/lumen.patch && rm /tmp/lumen.tgz /tmp/lumen.patch

RUN python -m pip install --no-cache-dir --no-deps --target /opt/audio \
        librosa==0.11.0 audioread==3.0.1 numba==0.61.2 llvmlite==0.44.0 pooch==1.8.2 \
        soxr==0.5.0.post1 soundfile==0.13.1 cffi==1.17.1 pycparser==2.22 platformdirs==4.3.8 \
        decorator==5.2.1 lazy_loader==0.4 msgpack==1.1.0 \
    && ln -s /opt/tianyi/nava/deps/torchaudio /opt/tianyi/nava/deps/torchaudio-*.dist-info \
        /opt/tianyi/wam/sklearn /opt/tianyi/wam/joblib /opt/tianyi/wam/threadpoolctl.py /opt/audio/

COPY joyvasa-checkpoints.patch ascend910b/joyvasa.patch /tmp/
RUN root=/opt/tianyi/joyvasa && mkdir -p "$root" \
    && curl -fsSL --retry 3 https://codeload.github.com/jdh-algo/JoyVASA/tar.gz/916a90f8de490e8648fee460c1200bd5d9a795af -o /tmp/joy.tgz \
    && echo 'ba41918bcbe114727d389c7913d03bfcdfe35e9d3f47e5c08a5f50aa3b3ce1b0  /tmp/joy.tgz' | sha256sum -c - \
    && tar -xzf /tmp/joy.tgz --strip-components=1 -C "$root" --wildcards '*/src' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/joyvasa-checkpoints.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/joyvasa.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        rich==14.0.0 markdown-it-py==3.0.0 mdurl==0.1.2 pygments==2.19.2 pykalman==0.9.7 \
        tyro==0.9.17 docstring-parser==0.16 shtab==1.7.2 typeguard==4.4.2 \
    && ln -s /opt/wan/cv2 /opt/wan/timm /opt/wan/imageio /opt/wan/imageio-*.dist-info "$root/" \
    && rm /tmp/joy.tgz /tmp/joyvasa-checkpoints.patch /tmp/joyvasa.patch

COPY ascend910b/liveportrait.patch /tmp/
RUN root=/opt/tianyi/liveportrait && mkdir -p "$root" \
    && curl -fsSL --retry 3 https://codeload.github.com/KlingAIResearch/LivePortrait/tar.gz/9b294b3d0536135442ea73cb01e6cb3ca7029dd3 -o /tmp/live.tgz \
    && echo '14db8304a3eb98461ec5c19f95a1b46b996ea7daa9cbbcf113b9139d60e0f3be  /tmp/live.tgz' | sha256sum -c - \
    && tar -xzf /tmp/live.tgz --strip-components=1 -C "$root" --wildcards '*/src' '*/LICENSE' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/liveportrait.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        onnxruntime==1.20.1 pykalman==0.9.7 tyro==0.8.5 docstring-parser==0.16 shtab==1.7.1 \
        rich==13.7.1 markdown-it-py==3.0.0 mdurl==0.1.2 pygments==2.18.0 \
    && ln -s /opt/wan/cv2 /opt/wan/imageio /opt/wan/imageio-*.dist-info "$root/" \
    && rm /tmp/live.tgz /tmp/liveportrait.patch

COPY model-sources.env ascend910b/rit.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/rit && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/lezhang7/RiT/tar.gz/$RIT_REVISION" -o /tmp/rit.tgz \
    && echo 'd938204568739290cfc457096e5be5860dea0448fca5c6af38955e0b8b26c895  /tmp/rit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/rit.tgz -C "$root" --strip-components=1 --wildcards --no-wildcards-match-slash \
        '*/denoiser.py' '*/model.py' '*/rae.py' '*/rae_decoder.py' '*/util/model_util.py' '*/util/mae_utils.py' \
        '*/util/__init__.py' '*/decoder_config/dinov2_small' '*/stats/RAE_DINOv2_small' '*/LICENSE' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/rit.patch \
    && ln -s /opt/wan/timm /opt/wan/cv2 "$root/" \
    && rm /tmp/rit.tgz /tmp/model-sources.env /tmp/rit.patch

COPY --from=philox /tmp/_spmc.so /opt/tianyi/ultrashape/
COPY --from=philox /tmp/cubvh/LICENSE /opt/tianyi/ultrashape/LICENSE.cubvh
COPY model-sources.env hy3d-bench-inference.patch ultrashape-inference.patch ascend910b/hy3d-bench.patch ascend910b/ultrashape.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/ultrashape \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/HY3D-Bench/tar.gz/$HY3D_BENCH_REVISION" -o /tmp/hy3d-bench.tgz \
    && tar xzf /tmp/hy3d-bench.tgz --strip-components=1 -C "$root" --wildcards '*/baselines' '*/LICENSE' \
    && mv "$root/LICENSE" "$root/LICENSE.hy3d-bench" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/hy3d-bench-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/hy3d-bench.patch \
    && curl -fsSL --retry 3 "https://codeload.github.com/PKU-YuanGroup/UltraShape-1.0/tar.gz/$ULTRASHAPE_REVISION" -o /tmp/ultrashape.tgz \
    && tar xzf /tmp/ultrashape.tgz --strip-components=1 -C "$root" --wildcards \
        '*/configs/infer_dit_refine.yaml' '*/scripts/infer_dit_refine.py' '*/ultrashape' '*/LICENSE' '*/Notice.txt' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/ultrashape-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/ultrashape.patch \
    && mv "$root/scripts/infer_dit_refine.py" "$root/" \
    && ln -s /opt/tianyi/lightningdit/torchdiffeq /opt/tianyi/arm-nss/torchmetrics* /opt/tianyi/arm-nss/lightning_utilities* "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" pytorch-lightning==2.6.6 \
    && rm /tmp/hy3d-bench* /tmp/ultrashape* /tmp/model-sources.env

# LTX pose alignment still uses the CPU detector.
COPY ascend910b/openpose.patch /tmp/openpose.patch
RUN root=/opt/tianyi/coco-keypoints \
    && cp -R /opt/tianyi/annotators-openpose "$root" \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/openpose.patch \
    && rm /tmp/openpose.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" pycocotools==2.0.11

ARG INSTANTIR_REVISION=183ccf559446f472e4a10a276f0ecf908df4adb7
RUN root=/opt/tianyi/instantir && source="InstantIR-$INSTANTIR_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/instantX-research/InstantIR/tar.gz/$INSTANTIR_REVISION" -o /tmp/instantir.tgz \
    && echo '64072424c95352aba7feab57c171c18e73414376c8447a38a8dc78c295bdc63c  /tmp/instantir.tgz' | sha256sum -c - \
    && tar -xzf /tmp/instantir.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/infer.py" \
        "$source/module" "$source/pipelines/sdxl_instantir.py" "$source/schedulers/lcm_single_step_scheduler.py" \
    && rm /tmp/instantir.tgz \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        diffusers==0.28.1 transformers==4.36.2 tokenizers==0.15.2 peft==0.10.0 \
        accelerate==0.25.0 huggingface-hub==0.23.5

COPY --from=surfa /opt/surfa /opt/tianyi/wavedit/deps
RUN root=/opt/tianyi/wavedit/deps \
    && ln -s /opt/sd15/numpy /opt/sd15/numpy-1.26.4.dist-info "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        antspyx==0.6.1 nibabel==5.3.2 PyWavelets==1.8.0 monai==1.5.0 xxhash==3.5.0 \
        pandas==2.2.3 tzdata==2025.2 pytz==2025.2 statsmodels==0.14.5 patsy==1.0.1 ml-dtypes==0.5.3

ARG WAVEDIT_REVISION=8718f5cd8f22f6f286c2361315aee6b563b62cc2
ARG MEDICALNET_REVISION=20f76aaab5cac8056eaf50b79ed97c09dbfbd3bd
ARG SYNTHSTRIP_REVISION=cf4bccf24875a47245b4df9fc9372d0f1c3d784f
COPY wavedit-sampling.patch ascend910b/wavedit.patch /tmp/
RUN root=/opt/tianyi/wavedit && source="WaveDiT-$WAVEDIT_REVISION" \
    && medicalnet="https://raw.githubusercontent.com/Tencent/MedicalNet/$MEDICALNET_REVISION" \
    && synthstrip="https://raw.githubusercontent.com/freesurfer/freesurfer/$SYNTHSTRIP_REVISION" \
    && mkdir -p "$root/medicalnet" "$root/synthstrip" \
    && curl -fsSL --retry 3 "https://codeload.github.com/sisinflab/WaveDiT/tar.gz/$WAVEDIT_REVISION" -o /tmp/wavedit.tgz \
    && echo 'e84942e23de701b4ea1f1d13a782e471d227d2eed0ce6e46313484151289769b  /tmp/wavedit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/wavedit.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/wavedit" "$source/scripts/generate.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/wavedit-sampling.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/wavedit.patch \
    && rm /tmp/wavedit.tgz /tmp/wavedit-sampling.patch /tmp/wavedit.patch \
    && curl -fsSL --retry 3 "$medicalnet/LICENSE" -o "$root/medicalnet/LICENSE" \
    && curl -fsSL --retry 3 "$medicalnet/models/resnet.py" -o "$root/medicalnet/resnet.py" \
    && curl -fsSL --retry 3 "$synthstrip/mri_synthstrip/mri_synthstrip" -o "$root/synthstrip/mri_synthstrip.py" \
    && curl -fsSL --retry 3 "$synthstrip/LICENSE.txt" -o "$root/synthstrip/LICENSE.txt"

ARG IMDB2_CONVERTER_REVISION=8c994deaf526ee9109d93850824166dee6a86286
RUN root=/opt/tianyi/imdb2 \
    && mkdir -p "$root" \
    && release="https://raw.githubusercontent.com/krithikarangarajan-coe/imdb_ibia/$IMDB2_CONVERTER_REVISION" \
    && curl -fsSL --retry 3 "$release/LICENSE" -o "$root/LICENSE" \
    && curl -fsSL --retry 3 "$release/deidentification/dicom_to_png.py" -o "$root/dicom_to_png.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        pydicom==3.0.1 pylibjpeg==2.0.1 pylibjpeg-libjpeg==2.3.0

ARG IMM_REVISION=e124a9d40ffa4ace9680a0bbbae6894e2fabc250
RUN root=/opt/tianyi/imm \
    && source="imm-$IMM_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/lumalabs/imm/tar.gz/$IMM_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/LICENSE" "$source/dnnlib" \
            "$source/torch_utils" "$source/training" "$source/configs/im256_generate_images.yaml" \
    && ln -s /opt/tianyi/make-it-animatable/timm /opt/tianyi/make-it-animatable/timm-*.dist-info \
        /opt/sd15/numpy /opt/sd15/numpy-1.26.4.dist-info "$root/"
COPY --from=imm_noise /tmp/_imm_normal.so /opt/tianyi/imm/
COPY --from=imm_noise /tmp/sfu/LICENSE /opt/tianyi/imm/SFU-Sim.LICENSE

COPY model-sources.env terdit-ternary.patch ascend910b/terdit.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/terdit && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Lucky-Lance/TerDiT/tar.gz/$TERDIT_REVISION" -o /tmp/terdit.tgz \
    && echo '388ca062a159a9c951f53e0e5dc6699b6c7ef9dc461d4d818e0d8bb095db84d2  /tmp/terdit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/terdit.tgz -C "$root" --strip-components=1 --wildcards --no-wildcards-match-slash \
        '*/class_to_idx.json' '*/models.py' '*/diffusion' '*/LICENSE' '*/fairscale/LICENSE' \
        '*/fairscale/NOTICE' '*/fairscale/fairscale/nn/model_parallel' \
    && touch "$root/fairscale/fairscale/__init__.py" "$root/fairscale/fairscale/nn/__init__.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/terdit-ternary.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/terdit.patch \
    && rm /tmp/terdit.tgz /tmp/terdit-ternary.patch /tmp/terdit.patch /tmp/model-sources.env

RUN source=https://raw.githubusercontent.com/xavysp/DexiNed/08ed67ad0579f3969536a9719cdc1b829fb74fc1 \
    && root=/opt/dexined/tianyi_dexined && mkdir -p "$root" \
    && curl -fsSL --retry 3 "$source/model.py" -o "$root/model.py" \
    && curl -fsSL --retry 3 "$source/LICENSE" -o "$root/LICENSE"

COPY ascend910b/pixnerd.patch /tmp/
ARG PIXNERD_REVISION=6da060bd4b11a4a0ac2443a31b79701090e23c23
RUN root=/opt/tianyi/pixnerd && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/MCG-NJU/PixNerd/tar.gz/$PIXNERD_REVISION" -o /tmp/pixnerd.tgz \
    && echo 'c9dabb78bf2237011483af22809d659c8d4181c94f394d87ec8910b4826e8a00  /tmp/pixnerd.tgz' | sha256sum -c - \
    && tar -xzf /tmp/pixnerd.tgz -C "$root" --strip-components=1 --wildcards --no-wildcards-match-slash \
        '*/LICENSE' '*/src/__init__.py' '*/src/diffusion' '*/src/models' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/pixnerd.patch \
    && rm /tmp/pixnerd.tgz /tmp/pixnerd.patch

COPY ascend910b/voxtell.patch /tmp/
ARG VOXTELL_REVISION=14f459ee30a92fd3c3668a667fc33ff9b7b8d981
RUN root=/opt/tianyi/voxtell \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        "https://codeload.github.com/MIC-DKFZ/VoxTell/tar.gz/$VOXTELL_REVISION" \
        nnunetv2==2.7.0 acvl-utils==0.2.6 dynamic-network-architectures==0.4.2 \
        batchgenerators==0.25.1 batchgeneratorsv2==0.3.2 SimpleITK==2.3.1 \
        blosc2==3.5.1 msgpack==1.1.1 ndindex==1.10.0 numexpr==2.10.2 py-cpuinfo==9.0.0 \
        positional-encodings==6.0.3 connected-components-3d==3.26.1 \
        pydicom==3.0.2 rt-utils==2.5.0 platformdirs==4.3.8 \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/voxtell.patch \
    && ln -s /opt/tianyi/wavedit/deps/nibabel "$root/" \
    && rm /tmp/voxtell.patch

COPY model-sources.env diffree-own-clip.patch ascend910b/diffree.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/diffree && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/OpenGVLab/Diffree/tar.gz/$DIFFREE_REVISION" -o /tmp/diffree.tgz \
    && tar -xzf /tmp/diffree.tgz -C "$root" --strip-components=1 \
        "Diffree-$DIFFREE_REVISION/app.py" "Diffree-$DIFFREE_REVISION/LICENSE" \
        "Diffree-$DIFFREE_REVISION/config/generate.yaml" "Diffree-$DIFFREE_REVISION/stable_diffusion/ldm" "Diffree-$DIFFREE_REVISION/stable_diffusion/LICENSE" \
    && sed '/^parser = ArgumentParser()/,$d; /import gradio as gr/d; /sys.path.append/d' "$root/app.py" > "$root/diffree_sampler.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/diffree-own-clip.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/diffree.patch \
    && sed -i '/^import clip$/d' "$root/stable_diffusion/ldm/modules/encoders/modules.py" \
    && sed -i '/^from taming.modules.vqvae/d' "$root/stable_diffusion/ldm/models/autoencoder.py" \
    && sed -i 's/pytorch_lightning.utilities.distributed/pytorch_lightning.utilities.rank_zero/g' "$root"/stable_diffusion/ldm/models/diffusion/ddpm*.py \
    && python -m pip install --no-cache-dir --no-deps --target "$root" torchmetrics==1.9.0 \
    && rm /tmp/diffree.tgz /tmp/diffree*.patch /tmp/model-sources.env

ARG MESHGPT_BGE_REVISION=a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
COPY requirements-meshgpt-preview.txt /tmp/
RUN root=/opt/tianyi/meshgpt-preview \
    && python -m pip install --target "$root" --no-deps --no-cache-dir -r /tmp/requirements-meshgpt-preview.txt \
    && sed -i -e 's/from packaging import version$/from packaging import version as packaging_version/' \
        -e 's/version\.parse/packaging_version.parse/g' \
        -e 's/self.print(/print(/' -e 's/{__version__}/{version}/' \
        -e "s/map_location = 'cpu')/map_location = 'cpu', weights_only = False)/" \
        "$root/pytorch_custom_utils/save_load.py" \
    && sed -i -e "s/from_pretrained(name)/from_pretrained(name, revision='$MESHGPT_BGE_REVISION')/g" \
        -e '/AutoModel.from_pretrained/s/)$/, use_safetensors=True)/' \
        -e 's/torch.cuda.is_available()/torch.npu.is_available()/g' \
        -e 's/model.to("cuda")/model.to("npu:0")/' \
        "$root/classifier_free_guidance_pytorch/bge.py" \
    && sed -i -e '1a from contextlib import nullcontext' \
        -e 's/torch.backends.cuda.sdp_kernel(\*\*self.sdp_kwargs)/nullcontext()/' \
        "$root/x_transformers/attend.py" \
    && ln -s /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/requirements-meshgpt-preview.txt

ARG MICHELANGELO_REVISION=6d83b0bacef92715dd5179d45647ed9a3d39bc95
COPY ascend910b/michelangelo.patch /tmp/
RUN root=/opt/tianyi/michelangelo \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/NeuralCarver/Michelangelo/tar.gz/$MICHELANGELO_REVISION" -o /tmp/michelangelo.tar.gz \
    && tar xzf /tmp/michelangelo.tar.gz -C "$root" --strip-components=1 --wildcards '*/michelangelo/*' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/michelangelo.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" webdataset==0.2.86 braceexpand==0.1.7 \
    && rm /tmp/michelangelo.tar.gz /tmp/michelangelo.patch

ARG MOTIONSTREAMER_REVISION=8aace3f6f5f564ae1518aa77d925ae1380070c80
COPY ascend910b/motionstreamer.patch /tmp/
RUN root=/opt/tianyi/motionstreamer \
    && mkdir -p "$root/src" \
    && curl -fsSL "https://codeload.github.com/zju3dv/MotionStreamer/tar.gz/$MOTIONSTREAMER_REVISION" -o /tmp/motionstreamer.tar.gz \
    && tar xzf /tmp/motionstreamer.tar.gz -C "$root/src" --strip-components=1 --wildcards \
        '*/models' '*/utils' '*/visualization' '*/Evaluator_272/mld' '*/reference_end_latent_t2m_272.npy' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root/src" < /tmp/motionstreamer.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        sentence-transformers==3.2.1 pytorch-lightning==2.2.4 lightning-utilities==0.11.8 torchmetrics==1.4.3 \
    && rm /tmp/motionstreamer.tar.gz /tmp/motionstreamer.patch

COPY model-sources.env dvlt-geometry-imports.patch ascend910b/dvlt.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/dvlt && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/nv-tlabs/dvlt/tar.gz/$DVLT_REVISION" -o /tmp/dvlt.tgz \
    && tar -xzf /tmp/dvlt.tgz --strip-components=1 -C "$root" --wildcards '*/src' '*/LICENSE' '*/LICENSES' '*/THIRD_PARTY_LICENSES.md' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/dvlt-geometry-imports.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/dvlt.patch \
    && python -m pip install --no-cache-dir --no-deps --target /opt/eth3d hydra-core==1.3.2 omegaconf==2.3.1 \
    && rm /tmp/dvlt.tgz /tmp/dvlt*.patch /tmp/model-sources.env

COPY model-sources.env ascend910b/vgg-ttt.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/vgg-ttt && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/nv-dvl/vgg-ttt/tar.gz/$VGG_TTT_REVISION" -o /tmp/vgg-ttt.tgz \
    && tar -xzf /tmp/vgg-ttt.tgz --strip-components=1 -C "$root" --wildcards '*/vggttt' '*/LICENSE' '*/THIRD_PARTY_LICENSES.md' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/vgg-ttt.patch \
    && rm /tmp/vgg-ttt.tgz /tmp/vgg-ttt.patch /tmp/model-sources.env

ARG OPENVID_REVISION=215fa7dc8adbc76cb183b4704c463b312181d3d1
COPY ascend910b/openvid.patch /tmp/
RUN root=/opt/tianyi/openvid && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/NJU-PCALab/OpenVid/tar.gz/$OPENVID_REVISION" -o /tmp/openvid.tgz \
    && tar -xzf /tmp/openvid.tgz --strip-components=1 -C "$root" --wildcards \
        '*/openvid/acceleration/checkpoint.py' '*/openvid/acceleration/communications.py' \
        '*/openvid/acceleration/parallel_states.py' '*/openvid/models/layers/blocks.py' \
        '*/openvid/models/stdit/stdit.py' '*/openvid/models/text_encoder/t5.py' \
        '*/openvid/models/vae/vae.py' '*/openvid/schedulers/iddpm' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/openvid.patch \
    && ln -s /opt/flux/sentencepiece /opt/flux/sentencepiece-0.2.1.dist-info "$root/" \
    && rm /tmp/openvid.tgz /tmp/openvid.patch

ARG STORYMAKER_REVISION=a7ce766dc30753c126c14247989f8664daca0369
RUN root=/opt/tianyi/storymaker \
    && source="StoryMaker-$STORYMAKER_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/RedAIGC/StoryMaker/tar.gz/$STORYMAKER_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/pipeline_sdxl_storymaker.py" "$source/ip_adapter" \
    && cp /usr/share/common-licenses/Apache-2.0 "$root/LICENSE"

COPY model-sources.env ascend910b/facm.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/facm && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ali-vilab/FACM/tar.gz/$FACM_REVISION" \
        | tar -xz -C "$root" --strip-components=1 --wildcards '*/sampler.py' '*/ldit' '*/LICENSE' \
    && sed -i 's/\.cuda()/\.to("npu:0")/g' "$root/ldit/model_manager.py" "$root/ldit/vavae.py" \
    && sed -i 's/[[:blank:]]*$//' "$root/sampler.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/facm.patch \
    && ln -s /opt/wan/timm /opt/vbench/fairscale "$root/" \
    && rm /tmp/facm.patch /tmp/model-sources.env

COPY model-sources.env anyflow-diffusers038.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/anyflow && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVlabs/AnyFlow/tar.gz/$ANYFLOW_REVISION" -o /tmp/anyflow.tgz \
    && tar xzf /tmp/anyflow.tgz --strip-components=1 -C "$root" \
        "AnyFlow-$ANYFLOW_REVISION/far" "AnyFlow-$ANYFLOW_REVISION/LICENSE" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/anyflow-diffusers038.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/tr450" transformers==4.50.0 \
    && rm /tmp/anyflow.tgz /tmp/anyflow-diffusers038.patch /tmp/model-sources.env

COPY ascend910b/anyflow.patch /tmp/
RUN root=/opt/tianyi/anyflow \
    && sed -i 's/[[:space:]]*$//' "$root/far/models/transformer_far_wan_model.py" "$root/far/pipelines/pipeline_wan_anyflow.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/anyflow.patch \
    && rm /tmp/anyflow.patch

ARG VBVR_REVISION=14883ca418249c2d36e48c9f7935b93a87df047a
RUN root=/opt/tianyi/vbvr-ltx23 && mkdir -p "$root" \
    && source="VBVR-Wan2.2-$VBVR_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Video-Reason/VBVR-Wan2.2/tar.gz/$VBVR_REVISION" -o /tmp/vbvr.tgz \
    && tar xzf /tmp/vbvr.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/diffsynth" \
    && sed -i '/^from \.data import /d' "$root/diffsynth/core/__init__.py" \
    && sed -i '/^from \.flow_match /!d' "$root/diffsynth/diffusion/__init__.py" \
    && sed -i '/^from modelscope import snapshot_download$/d; /^            snapshot_download(/i\            from modelscope import snapshot_download' "$root/diffsynth/core/loader/config.py" \
    && rm /tmp/vbvr.tgz

RUN root=/opt/tianyi/one2345/deps \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        openai-clip==1.0.1 yacs==0.1.8 pyhocon==0.3.61 loguru==0.7.3 \
        rembg==2.0.63 PyMatting==1.1.16 jsonschema==4.26.0 jsonschema-specifications==2025.9.1 \
        referencing==0.37.0 rpds-py==0.30.0 \
    && ln -s /opt/sam/segment_anything /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && ln -s /opt/audio/numba /opt/audio/llvmlite /opt/audio/pooch /opt/audio/platformdirs "$root/" \
    && ln -s /opt/tianyi/ultrashape/lightning_fabric /opt/tianyi/ultrashape/pytorch_lightning* /opt/tianyi/arm-nss/torchmetrics* /opt/tianyi/arm-nss/lightning_utilities* "$root/"

ARG ONE2345_REVISION=9d5e3a07ce3a830bf4178cada6670996bf94d037
COPY one2345-inference.patch ascend910b/one2345.patch /tmp/
COPY one2345-inplace-abn.py /opt/tianyi/one2345/deps/inplace_abn.py
RUN root=/opt/tianyi/one2345 \
    && source="One-2-3-45-$ONE2345_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/One-2-3-45/One-2-3-45/tar.gz/$ONE2345_REVISION" -o /tmp/one2345.tgz \
    && tar -xzf /tmp/one2345.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/run.py" \
        "$source/configs" "$source/ldm" "$source/elevation_estimate" "$source/reconstruction" "$source/utils" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/one2345-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/one2345.patch \
    && sed -i 's/torch\.cuda\.empty_cache()/torch.npu.empty_cache()/g' "$root/run.py" "$root/utils/zero123_utils.py" \
        "$root/reconstruction/models/trainer_generic.py" \
    && sed -i 's/clip.load(name=model, device=device, jit=jit)/clip.load(name=model, device=device, jit=jit, download_root=torch.hub.get_dir())/' \
        "$root/ldm/modules/encoders/modules.py" \
    && rm /tmp/one2345.tgz /tmp/one2345-inference.patch /tmp/one2345.patch

ARG FLASHDREAMS_REVISION=67f91af7e7744d0b208574581e0648a4c1a0d3dd
COPY omnidreams-text-encoder.patch ascend910b/omnidreams.patch /tmp/
RUN root=/opt/tianyi/flashdreams \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVIDIA/flashdreams/tar.gz/$FLASHDREAMS_REVISION" -o /tmp/flashdreams.tgz \
    && tar -xzf /tmp/flashdreams.tgz --strip-components=1 -C "$root" \
        "flashdreams-$FLASHDREAMS_REVISION/LICENSE" "flashdreams-$FLASHDREAMS_REVISION/LICENSES" \
        "flashdreams-$FLASHDREAMS_REVISION/NOTICE" "flashdreams-$FLASHDREAMS_REVISION/flashdreams/flashdreams" \
        "flashdreams-$FLASHDREAMS_REVISION/integrations_v2/omnidreams" \
    && patch --ignore-whitespace --fuzz=0 -p1 -d "$root" < /tmp/omnidreams-text-encoder.patch \
    && patch --ignore-whitespace --fuzz=0 -p1 -d "$root" < /tmp/omnidreams.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        loguru==0.7.3 nvidia-ml-py==13.615.71 triton==3.8.0 tyro==1.0.17 docstring-parser==0.18.0 typeguard==4.7.0 \
    && ln -s /opt/wan/timm /opt/wan/cv2 /opt/wan/imageio "$root/" \
    && rm /tmp/flashdreams.tgz /tmp/omnidreams-text-encoder.patch /tmp/omnidreams.patch

ARG FIXER_REVISION=b39dfcaf4eeec90dc943b057ff368c16252c6c6e
COPY fixer_runtime/fixer_ops.py /opt/tianyi/fixer/
COPY ascend910b/fixer.patch /tmp/
RUN root=/opt/tianyi/fixer \
    && curl -fsSL --retry 3 "https://codeload.github.com/nv-tlabs/Fixer/tar.gz/$FIXER_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src' '*/LICENSE.txt' '*/THIRD_PARTY_LICENSE.txt' \
    && python -m pip install --no-cache-dir --no-deps --target "$root" cosmos-predict2==1.0.9 \
    && patch --ignore-whitespace --fuzz=0 -p1 -d "$root" < /tmp/fixer.patch \
    && rm /tmp/fixer.patch

COPY model-sources.env invsr-dataset-import.patch ascend910b/invsr.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/invsr && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/zsyOAOA/InvSR/tar.gz/$INVSR_REVISION" -o /tmp/invsr.tgz \
    && tar -xzf /tmp/invsr.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/src/diffusers/*' '*/utils/*' '*/configs/sample-sd-turbo.yaml' '*/sampler_invsr.py' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/invsr-dataset-import.patch \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/invsr.patch \
    && ln -s /opt/wan/cv2 "$root/" \
    && rm /tmp/invsr.tgz /tmp/invsr-dataset-import.patch /tmp/invsr.patch /tmp/model-sources.env

COPY model-sources.env diffbir-validation-lpips.patch ascend910b/diffbir.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/diffbir-v1 && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/XPixelGroup/DiffBIR/tar.gz/$DIFFBIR_V1_REVISION" -o /tmp/diffbir.tgz \
    && echo '5d969f0a6a8267ad9eaabb0915b3f3bc2db5aa3c138e12b197e25d07bc21fbd7  /tmp/diffbir.tgz' | sha256sum -c - \
    && tar -xzf /tmp/diffbir.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/inference.py' '*/configs/model/*' '*/ldm/*' '*/model/*' '*/utils/*' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/diffbir-validation-lpips.patch \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/diffbir.patch \
    && ln -s /opt/tianyi/stablesr-turbo/open_clip /opt/wan/timm /opt/wan/cv2 \
        /opt/pixart/ftfy /opt/pixart/wcwidth /opt/comfy/kornia /opt/comfy/kornia_rs /opt/tianyi/lbm/src/lpips "$root/" \
    && rm /tmp/diffbir.tgz /tmp/diffbir-validation-lpips.patch /tmp/diffbir.patch /tmp/model-sources.env

ARG ZENCTRL_REVISION=542415e3d13f1ce7880a036c6681e9bbb1ba187d
RUN root=/opt/tianyi/zenctrl && src="ZenCtrl-$ZENCTRL_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/FotographerAI/ZenCtrl/tar.gz/$ZENCTRL_REVISION" -o /tmp/zenctrl.tgz \
    && echo 'cd3330bef01a4e2edb00ba201530b6fce29d92d6c5a750e6f73dd0f2cf4bf5f3  /tmp/zenctrl.tgz' | sha256sum -c - \
    && tar -xzf /tmp/zenctrl.tgz -C "$root" --strip-components=1 "$src/LICENSE" "$src/flux" \
    && rm /tmp/zenctrl.tgz

ARG VISTA_REVISION=cc9821b4253ca7987c32757613d2fc2448fa9f5d
COPY ascend910b/vista.patch /tmp/
RUN root=/opt/tianyi/vista/src && src="Vista-$VISTA_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/OpenDriveLab/Vista/tar.gz/$VISTA_REVISION" -o /tmp/vista.tgz \
    && echo '163468a6e664aa7eab8830faab64f3f940b5f8c2e2af96370d2318b7f21561cf  /tmp/vista.tgz' | sha256sum -c - \
    && tar -xzf /tmp/vista.tgz -C "$root" --strip-components=1 \
        "$src/LICENSE" "$src/configs/inference/vista.yaml" "$src/vwm" "$src/init_proj_path.py" "$src/sample.py" "$src/sample_utils.py" \
    && tar -xOf /tmp/vista.tgz "$src/train.py" \
        | sed -n '/^import imageio$/p; /^def save_img_seq_to_video(/,/^$/p' > "$root/video_writer.py" \
    && grep -q '^def save_img_seq_to_video(' "$root/video_writer.py" \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/vista.patch \
    && ln -s /opt/tianyi/stablesr-turbo/open_clip /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/vista.tgz /tmp/vista.patch

ARG LGM_REVISION=fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c
COPY --from=lgm_raster /tmp/blend.so /opt/tianyi/lgm/
COPY ascend910b/lgm.patch /tmp/
COPY ascend910b/LGM_RASTER_LICENSE.md /opt/tianyi/lgm/
RUN root=/opt/tianyi/lgm && src="LGM-$LGM_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/3DTopia/LGM/tar.gz/$LGM_REVISION" -o /tmp/lgm.tgz \
    && echo 'e77941a91b66c997fc8193d0cefe9b98cbd45ae246ad76afc3b9a6d3ef5413d9  /tmp/lgm.tgz' | sha256sum -c - \
    && tar -xzf /tmp/lgm.tgz -C "$root" --strip-components=1 "$src/LICENSE" "$src/core" \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/lgm.patch \
    && sed -i '/^    def state_dict/,/^    def forward_gaussians/{ /^    def forward_gaussians/!d; }; /^    def forward(/,$d' "$root/core/models.py" \
    && sed -i '/^    def render(/,/^    def save_ply(/{ /^    def save_ply(/!d; }; /^    def load_ply(/,$d' "$root/core/gs.py" \
    && sed -i '/^def orbit_camera_jitter(/,$d' "$root/core/utils.py" \
    && ln -s /opt/tianyi/geoquery/python/plyfile.py "$root/" \
    && rm /tmp/lgm.tgz /tmp/lgm.patch

FROM ascend_env AS ascend_runtime
COPY --from=ascend_extensions / /

COPY video-sources.env ascend910b/vace-preview.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/vace-preview && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Wan-Video/Wan2.1/tar.gz/$WAN21_REVISION" -o /tmp/wan21.tgz \
    && echo 'c3fd208c5b1169023ff024eeb56af6b75e6a4515ade74f871924eeee03e7ebd6  /tmp/wan21.tgz' | sha256sum -c - \
    && tar xzf /tmp/wan21.tgz -C "$root" --strip-components=1 "Wan2.1-$WAN21_REVISION/wan" "Wan2.1-$WAN21_REVISION/LICENSE.txt" \
    && mv "$root/LICENSE.txt" "$root/wan/LICENSE.txt" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ali-vilab/VACE/tar.gz/$VACE_PREVIEW_REVISION" -o /tmp/vace.tgz \
    && echo 'cd857e45e6a6c2cc3d2664e1e1931a5df6fcc986e62605a275324fcd1a1cb6a2  /tmp/vace.tgz' | sha256sum -c - \
    && src="VACE-$VACE_PREVIEW_REVISION" \
    && tar xzf /tmp/vace.tgz -C "$root" --strip-components=1 "$src/LICENSE.txt" \
    && tar xzf /tmp/vace.tgz -C "$root" --strip-components=2 "$src/vace/models/__init__.py" "$src/vace/models/wan" "$src/vace/models/utils" \
    && : > "$root/models/__init__.py" && : > "$root/wan/__init__.py" && : > "$root/wan/modules/__init__.py" \
    && sed -i '/^class WanVaceMP/,$d' "$root/models/wan/wan_vace.py" \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/vace-preview.patch \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/wan21.tgz /tmp/vace.tgz /tmp/vace-preview.patch /tmp/video-sources.env

ARG PHANTOM_REVISION=bd84b602dcc949e23c89cbbf266b6f5975f2f025
COPY phantom-a100.patch ascend910b/phantom.patch /tmp/
RUN root=/opt/tianyi/phantom && src="Phantom-$PHANTOM_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Phantom-video/Phantom/tar.gz/$PHANTOM_REVISION" -o /tmp/phantom.tgz \
    && echo '8117f2d5d01f51880265c6162a3ad5ff31393e680d8d1a88fe4a0704ff75e320  /tmp/phantom.tgz' | sha256sum -c - \
    && tar xzf /tmp/phantom.tgz -C "$root" --strip-components=1 "$src/LICENSE.txt" "$src/phantom_wan" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/phantom-a100.patch \
    && patch --fuzz=0 --ignore-whitespace -p1 -d "$root" < /tmp/phantom.patch \
    && echo 'from .subject2video import Phantom_Wan_S2V' > "$root/phantom_wan/__init__.py" \
    && : > "$root/phantom_wan/modules/__init__.py" \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/phantom.tgz /tmp/phantom*.patch

ARG ERP_PROJECTION_REVISION=e28d873e8ad7c965a62d4177f87e36510b313162
RUN root=/opt/tianyi/erp-projection && mkdir -p "$root" \
    && src="ComfyUI-Panorama-Stickers-$ERP_PROJECTION_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/nomadoor/ComfyUI-Panorama-Stickers/tar.gz/$ERP_PROJECTION_REVISION" -o /tmp/erp.tgz \
    && echo '3df27ef5b4aaa38b0d038bf627c682c0a7d7ea6921e997e5684d5ad66b557b29  /tmp/erp.tgz' | sha256sum -c - \
    && tar xzf /tmp/erp.tgz -C "$root" --strip-components=1 "$src/LICENSE" "$src/comfyui_pano_suite" \
    && rm /tmp/erp.tgz

ARG HUMO_REVISION=845f44736e21be93aa5d8cf406b6eb01af9bff67
COPY humo-imports.patch ascend910b/humo.patch /tmp/
RUN root=/opt/tianyi/humo && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Phantom-video/HuMo/tar.gz/$HUMO_REVISION" -o /tmp/humo.tgz \
    && echo '155580a1a4714c146425930f017803e35e50740fa3ae54168aa0119f6e30d673  /tmp/humo.tgz' | sha256sum -c - \
    && tar xzf /tmp/humo.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/humo/*' '*/examples/audio1.wav' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/humo-imports.patch \
    && patch --fuzz=0 -l -d "$root" -p1 < /tmp/humo.patch \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        librosa==0.10.2.post1 soundfile==0.14.0 soxr==1.1.0 msgpack==1.1.1 decorator==4.4.2 \
    && rm /tmp/humo.tgz /tmp/humo*.patch

COPY video-sources.env ascend910b/video-as-prompt.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/video-as-prompt && mkdir -p "$root" \
    && src="Video-As-Prompt-$VIDEO_AS_PROMPT_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/bytedance/Video-As-Prompt/tar.gz/$VIDEO_AS_PROMPT_REVISION" -o /tmp/vap.tgz \
    && echo 'b262ab429beb82a0d157133032c232ce9cf2790b3c6d0fa0aad16e0beef7ebbb  /tmp/vap.tgz' | sha256sum -c - \
    && tar xzf /tmp/vap.tgz -C "$root" --strip-components=1 "$src/diffusers/src" "$src/diffusers/LICENSE" "$src/LICENSE" \
    && patch --fuzz=0 -l -d "$root" -p1 < /tmp/video-as-prompt.patch \
    && rm /tmp/vap.tgz /tmp/video-as-prompt.patch /tmp/video-sources.env

ARG MAGIHUMAN_REVISION=209209b7086eba2020c5439265221495a8357322
COPY magihuman-fp8-a100.patch ascend910b/magihuman-fp8.patch /tmp/
RUN root=/opt/tianyi/magihuman-fp8 \
    && src="daVinci-MagiHuman-$MAGIHUMAN_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/GAIR-NLP/daVinci-MagiHuman/tar.gz/$MAGIHUMAN_REVISION" -o /tmp/magi.tgz \
    && echo "ff9dc40ba91f03cd6947636ad1f5f30893f00981c8fde9e0ddfc9fcebeedb648  /tmp/magi.tgz" | sha256sum -c - \
    && tar xzf /tmp/magi.tgz -C "$root" --strip-components=1 "$src/inference" "$src/README.md" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/magihuman-fp8-a100.patch \
    && patch --fuzz=0 -l -p1 -d "$root" < /tmp/magihuman-fp8.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" unfoldNd==0.2.3 \
    && rm /tmp/magi.tgz /tmp/magihuman-fp8*.patch

ARG PMRF_REVISION=b6f16a41af45646a6a726f4fd55459b382594633
COPY ascend910b/pmrf.patch /tmp/
RUN root=/opt/tianyi/pmrf && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ohayonguy/PMRF/tar.gz/$PMRF_REVISION" -o /tmp/pmrf.tgz \
    && tar xzf /tmp/pmrf.tgz -C "$root" --strip-components=1 \
        "PMRF-$PMRF_REVISION/arch" "PMRF-$PMRF_REVISION/utils" "PMRF-$PMRF_REVISION/LICENSE" \
    && patch --fuzz=0 -l -p1 -d "$root" < /tmp/pmrf.patch \
    && ln -s /opt/wan/timm "$root/" \
    && curl -fsSL --retry 3 https://files.pythonhosted.org/packages/8b/06/f41e0d7b6404be190545cc81afb27f84497f8feb33ff6f3175e693817709/basicsr-fixed-1.4.2.tar.gz -o /tmp/basicsr.tgz \
    && tar xzf /tmp/basicsr.tgz -C "$root" --strip-components=1 \
        basicsr-fixed-1.4.2/basicsr basicsr-fixed-1.4.2/LICENSE.txt \
    && : > "$root/basicsr/__init__.py" && : > "$root/basicsr/data/__init__.py" \
    && echo 'from .img_util import img2tensor' > "$root/basicsr/utils/__init__.py" \
    && rm /tmp/pmrf.tgz /tmp/pmrf.patch /tmp/basicsr.tgz

ARG ONE_TO_ALL_REVISION=b3c9d886c93c43e767b995e93968708ee2d410cb
COPY one-to-all-a100.patch ascend910b/one-to-all.patch /tmp/
RUN root=/opt/tianyi/one-to-all && mkdir -p "$root" \
    && source="One-to-All-Animation-$ONE_TO_ALL_REVISION" \
    && curl -fsSL "https://codeload.github.com/ssj9596/One-to-All-Animation/tar.gz/$ONE_TO_ALL_REVISION" -o /tmp/one-to-all.tar.gz \
    && tar -xzf /tmp/one-to-all.tar.gz -C "$root" --strip-components=1 "$source/LICENSE" "$source/video-generation" \
    && patch --fuzz=0 -d "$root/video-generation" -p1 < /tmp/one-to-all-a100.patch \
    && mv "$root/video-generation/inference_1.3b.py" "$root/video-generation/one_to_all_author.py" \
    && patch --fuzz=0 -l -d "$root/video-generation" -p1 < /tmp/one-to-all.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        diffusers==0.33.0 transformers==4.40.1 tokenizers==0.19.1 peft==0.13.2 \
        accelerate==0.29.3 imageio==2.37.0 timm==1.0.12 \
    && ln -s /opt/tianyi/liveportrait/onnxruntime /opt/tianyi/liveportrait/onnxruntime-*.dist-info "$root/deps/" \
    && rm /tmp/one-to-all.tar.gz /tmp/one-to-all-a100.patch /tmp/one-to-all.patch

ARG SONY_CTM_REVISION=f034847c62532d79939adbe76af9ff33b9d6783d
COPY ascend910b/ctm.patch /tmp/
RUN root=/opt/tianyi/ctm && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/sony/ctm/tar.gz/$SONY_CTM_REVISION" -o /tmp/ctm.tar.gz \
    && echo "32d1cbb5250258db0277561286605b390b4ddf11743b6d349172a914f4b1b637  /tmp/ctm.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/ctm.tar.gz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE.txt' '*/code/LICENSE' '*/code/image_sample.py' '*/code/cm' '*/code/pg_modules/diffaug.py' \
    && patch --fuzz=0 -l -d "$root/code" -p1 < /tmp/ctm.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        blobfile==3.1.0 pycryptodomex==3.23.0 lxml==6.1.3 \
    && rm /tmp/ctm.tar.gz /tmp/ctm.patch

ARG STABLEDELIGHT_REV=b94737cf03ac03763e9bf95f415a82b3ba3f452d
RUN root=/opt/tianyi/stabledelight && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Stable-X/StableDelight/tar.gz/$STABLEDELIGHT_REV" -o /tmp/stabledelight.tar.gz \
    && echo "35a376d62cc9092a711c21f2f1a707ee790c99630c5f619c3df8582bf6d69f85  /tmp/stabledelight.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/stabledelight.tar.gz --strip-components=1 -C "$root" --wildcards \
        '*/README.md' '*/hubconf.py' '*/stabledelight/__init__.py' '*/stabledelight/system/pipeline_yoso_delight.py' \
    && cp /usr/share/common-licenses/Apache-2.0 "$root/LICENSE" \
    && rm /tmp/stabledelight.tar.gz

COPY --from=llama_cann /opt/tianyi/llama-vision /opt/tianyi/llama-vision
COPY video-sources.env /tmp/
RUN . /tmp/video-sources.env \
    && package=/opt/tianyi/coco-caption/pycocoevalcap \
    && mkdir -p "$package/bleu" "$package/cider" \
    && for file in license.txt bleu/bleu.py bleu/bleu_scorer.py cider/cider.py cider/cider_scorer.py; do \
        curl -fsSL --retry 3 "https://raw.githubusercontent.com/salaniz/pycocoevalcap/$COCO_CAPTION_REVISION/$file" -o "$package/$file" || exit 1; \
    done && rm /tmp/video-sources.env

ARG GIGATIME_REVISION=acc49b2567fd15ce95b5a82caaab5f0a295b88f7
RUN root=/opt/tianyi/gigatime \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/prov-gigatime/GigaTIME/tar.gz/$GIGATIME_REVISION" -o /tmp/gigatime.tar.gz \
    && echo '54b7eea39e27727695f10780dc3d4749921fd71eaac00d1c94014a083dfd6ea6  /tmp/gigatime.tar.gz' | sha256sum -c - \
    && tar xzf /tmp/gigatime.tar.gz --strip-components=1 -C "$root" \
        "GigaTIME-$GIGATIME_REVISION/LICENSE" "GigaTIME-$GIGATIME_REVISION/scripts/archs.py" \
    && rm /tmp/gigatime.tar.gz

ARG MERLIN_REVISION=e1552df771367aa2589ec7dcfd3151dc91f8ce74
COPY merlin-contrastive.patch /tmp/
RUN root=/opt/tianyi/merlin \
    && source="Merlin-$MERLIN_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/StanfordMIMI/Merlin/tar.gz/$MERLIN_REVISION" -o /tmp/merlin.tar.gz \
    && echo '5d3e5d0c289f922eaa5925a55a018c59b9978ecaa8c6632898696a50a1be60b7  /tmp/merlin.tar.gz' | sha256sum -c - \
    && tar xzf /tmp/merlin.tar.gz --strip-components=1 -C "$root" "$source/LICENSE" \
        "$source/merlin/models/build.py" "$source/merlin/models/i3res.py" "$source/merlin/models/inflate.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/merlin-contrastive.patch \
    && sed -i -E 's/checkpoint\.checkpoint\((self\.layer[1-4]), x\)/\1(x)/' "$root/merlin/models/i3res.py" \
    && ln -s /opt/tianyi/wavedit/deps/monai /opt/tianyi/wavedit/deps/nibabel "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" nltk==3.9.1 click==8.1.8 joblib==1.5.3 \
    && rm /tmp/merlin.tar.gz /tmp/merlin-contrastive.patch

FROM philox AS digit_build
COPY --from=ascend_runtime /usr/bin/patch /usr/bin/patch

ARG DIGIT_REVISION=cd6d8ca30a89d88cd5e4173ed4ec4e5f0d9493a1
ARG FAIRSEQ_REVISION=4a388e64cd646ed7d7ad8de8fae55df2b8eea91d
COPY digit-sample-seed.patch ascend910b/digit.patch /tmp/
RUN --mount=type=bind,from=ascend_runtime,source=/usr/local/lib/python3.10/site-packages,target=/opt/torch \
    root=/opt/tianyi/digit \
    && mkdir -p "$root" /tmp/fairseq \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/DAMO-NLP-SG/DiGIT/tar.gz/$DIGIT_REVISION', '/tmp/digit.tgz')" \
    && echo 'b6e6e8b16a84dcbc8d2a35ecfda68392cc012a497d6b443f603f5cf2b983431d  /tmp/digit.tgz' | sha256sum -c - \
    && tar xzf /tmp/digit.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/config' '*/fairseq_user' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/digit-sample-seed.patch \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/facebookresearch/fairseq/tar.gz/$FAIRSEQ_REVISION', '/tmp/fairseq.tgz')" \
    && echo '131c106573c9f6635120f286958906dbe7847576036d53d8e64d6ec3ce403ccc  /tmp/fairseq.tgz' | sha256sum -c - \
    && tar xzf /tmp/fairseq.tgz -C /tmp/fairseq --strip-components=1 \
    && python -m pip install --no-cache-dir --no-deps --target /tmp/digit-build pip==23.3.2 setuptools==79.0.1 wheel==0.45.1 Cython==0.29.37 \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=/tmp/digit-build:/opt/torch MAX_JOBS=2 env -u CUDA_HOME python -m pip install --no-cache-dir \
        --no-build-isolation --no-deps --target "$root/deps" /tmp/fairseq \
        hydra-core==1.0.7 omegaconf==2.0.6 antlr4-python3-runtime==4.8 \
        cffi==1.17.1 pycparser==2.22 bitarray==2.9.3 sacrebleu==2.4.3 colorama==0.4.6 portalocker==2.10.1 tabulate==0.9.0 lxml==5.4.0 \
        pandas==2.3.3 python-dateutil==2.9.0.post0 pytz==2026.3.post1 tzdata==2026.4 torch-fidelity==0.4.0 pytorch-fid==0.3.0 \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/digit.patch

FROM philox AS sf3d_build
COPY --from=ascend_runtime /usr/bin/patch /usr/bin/patch

COPY stable-fast-3d/Notice /opt/tianyi/stable-fast-3d/
COPY stable-fast-3d/inference.patch ascend910b/stable-fast-3d.patch /tmp/
RUN --mount=type=bind,from=ascend_runtime,source=/usr/local/lib/python3.10/site-packages,target=/opt/torch \
    . /tmp/model-sources.env \
    && root=/opt/tianyi/stable-fast-3d \
    && source="stable-fast-3d-$SF3D_REVISION" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/Stability-AI/stable-fast-3d/tar.gz/$SF3D_REVISION', '/tmp/sf3d.tgz')" \
    && echo 'de1252f8ea75d249dbffccaad2625be510d93dce7470722b412f278b61eeed9a  /tmp/sf3d.tgz' | sha256sum -c - \
    && tar xzf /tmp/sf3d.tgz -C "$root" --strip-components=1 "$source/sf3d" "$source/LICENSE.md" \
        "$source/load/tets/160_tets.npz" "$source/texture_baker" "$source/uv_unwrapper" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/inference.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/stable-fast-3d.patch \
    && export PYTHONPATH=/opt/torch MAX_JOBS=2 USE_CUDA=0 USE_METAL=0 USE_NATIVE_ARCH=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        CFLAGS="-O2 -g0 -fopenmp" CXXFLAGS="-O2 -g0 -fopenmp" LDFLAGS="-fopenmp" \
    && for ext in texture_baker uv_unwrapper; do \
        mv "$root/$ext" "/tmp/$ext" && cd "/tmp/$ext" \
            && python setup.py build_ext --build-lib "$root" \
            && cp "$ext/"*.py "$root/$ext/" || exit 1; \
    done \
    && rm /tmp/sf3d.tgz /tmp/inference.patch /tmp/stable-fast-3d.patch

FROM philox AS pixal3d_build
COPY --from=ascend_runtime /usr/bin/patch /usr/bin/patch
COPY model-sources.env pixal3d-inference.patch pixal3d-muxic500/build_bvh.py ascend910b/pixal3d-uv.cpp ascend910b/build-pixal3d.sh /tmp/pixal3d/
RUN --mount=type=bind,from=ascend_runtime,source=/usr/local/lib/python3.10/site-packages,target=/opt/torch \
    cd /tmp/pixal3d && PYTHONPATH=/opt/torch bash build-pixal3d.sh

FROM ascend_runtime AS ascend_geometry
COPY --from=sf3d_build /opt/tianyi/stable-fast-3d /opt/tianyi/stable-fast-3d
RUN root=/opt/tianyi/stable-fast-3d \
    && python -m pip install --no-cache-dir --no-deps --target "$root" open-clip-torch==2.24.0 \
    && ln -s /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth "$root/"

COPY video-sources.env lightx2v-causal-optional-imports.patch ascend910b/lightx2v-causal.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/lightx-causal && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ModelTC/LightX2V/tar.gz/$LIGHTX_CAUSAL_REVISION" -o /tmp/lightx.tgz \
    && echo '7ccdcc3ae8b653a8a9df559722fc48d9cc3d3a3f2920abe914ffc85ad48d58ec  /tmp/lightx.tgz' | sha256sum -c - \
    && tar xzf /tmp/lightx.tgz -C "$root" --strip-components=1 "LightX2V-$LIGHTX_CAUSAL_REVISION/lightx2v" "LightX2V-$LIGHTX_CAUSAL_REVISION/README.md" \
    && cd "$root" && patch --fuzz=0 -p1 < /tmp/lightx2v-causal-optional-imports.patch \
    && find lightx2v -name '*.py' -exec sed -i '/^import torch\.cuda\.amp as amp$/d; s/torch\.cuda/torch.npu/g; s/\.cuda(/.npu(/g; s/"cuda/"npu/g; s/\x27cuda/\x27npu/g; s/\.is_cuda/.is_npu/g' {} + \
    && patch --fuzz=0 -p1 < /tmp/lightx2v-causal.patch \
    && ln -s /opt/tianyi/lightx-distill/loguru /opt/tianyi/lightx-distill/prometheus_client \
        /opt/tianyi/lightx-distill/zmq /opt/tianyi/lightx-distill/pyzmq.libs "$root/" \
    && rm /tmp/lightx.tgz /tmp/video-sources.env /tmp/lightx2v-causal-optional-imports.patch /tmp/lightx2v-causal.patch

ARG RAVEN_REVISION=927255c3c7f52ff4513a456f1cfe68726f68d919
COPY ascend910b/raven.patch /tmp/
RUN root=/opt/tianyi/raven && mkdir -p "$root" \
    && source="RAVEN-$RAVEN_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/YanzuoLu/RAVEN/tar.gz/$RAVEN_REVISION" -o /tmp/raven.tgz \
    && echo 'de379057dc59c748b9ab269108ee748bd977682d5499a837c7229b1b7cf744f1  /tmp/raven.tgz' | sha256sum -c - \
    && tar xzf /tmp/raven.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/common" "$source/engines" "$source/utils" "$source/projects/wan_t2v" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/raven.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" tabulate==0.10.0 \
    && rm /tmp/raven.tgz /tmp/raven.patch
COPY ascend910b/raven_repeat.py /opt/tianyi/raven/projects/wan_t2v/modeling/pnp_repeat.py

COPY model-sources.env ascend910b/omnigen.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/omnigen && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/VectorSpaceLab/OmniGen/tar.gz/$OMNIGEN_REV" -o /tmp/omnigen.tgz \
    && echo '7874f2de3b0906f19988af74aa7737a4b7dcad6e086a7af2789b86cd23df32f6  /tmp/omnigen.tgz' | sha256sum -c - \
    && tar xzf /tmp/omnigen.tgz -C "$root" --strip-components=1 "OmniGen-$OMNIGEN_REV/LICENSE" "OmniGen-$OMNIGEN_REV/OmniGen" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/omnigen.patch \
    && ln -s /opt/phymotion/deps/transformers* /opt/sdxl030/tokenizers* /opt/sdxl030/peft* /opt/sdxl030/diffusers* "$root/" \
    && rm /tmp/omnigen.tgz /tmp/model-sources.env /tmp/omnigen.patch

ARG WORLDMIRROR_REVISION=c61300e47ce06db2f02c8e2551aae68be7ae3a0b
COPY ascend910b/worldmirror.patch /tmp/
RUN root=/opt/tianyi/worldmirror && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/tar.gz/$WORLDMIRROR_REVISION" -o /tmp/mirror.tgz \
    && echo 'c462b3d46fc6228cac8b611dddc8306a9ad89611929274dd3c95bb7b2f02caf2  /tmp/mirror.tgz' | sha256sum -c - \
    && tar xzf /tmp/mirror.tgz -C "$root" --strip-components=1 --wildcards '*/src' '*/License.txt' '*/Notice.txt' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/worldmirror.patch \
    && ln -s /opt/wan/cv2 "$root/" \
    && rm /tmp/mirror.tgz /tmp/worldmirror.patch

ARG FREESPLATTER_REVISION=70ef1ff0a8b618d80aab6eaad3cc580536da2ece
COPY freesplatter-pose-imports.patch ascend910b/freesplatter.patch /tmp/
RUN root=/opt/tianyi/freesplatter && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/TencentARC/FreeSplatter/tar.gz/$FREESPLATTER_REVISION" -o /tmp/fs.tgz \
    && echo '1227c415dd7653ab3e8e5df7d4cd8490259d737f0986b43cf9932dfb435a7f6f  /tmp/fs.tgz' | sha256sum -c - \
    && tar xzf /tmp/fs.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE.txt' '*/configs/freesplatter-scene.yaml' '*/freesplatter' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/freesplatter-pose-imports.patch \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/freesplatter.patch \
    && ln -s /opt/sd15/cv2 /opt/wan/imageio "$root/" \
    && rm /tmp/fs.tgz /tmp/freesplatter-pose-imports.patch /tmp/freesplatter.patch

# PiD only needs the 4x network and FLUX encoder from the training package.
COPY model-sources.env ascend910b/pid.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/pid && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/nv-tlabs/PiD/tar.gz/$PID_REVISION" -o /tmp/pid.tgz \
    && echo '826c14e769074f7a970cbdbf87f44282f593a3ba01eed7435d6c367a3aed88bc  /tmp/pid.tgz' | sha256sum -c - \
    && tar xzf /tmp/pid.tgz -C "$root" --strip-components=1 --wildcards '*/pid' '*/LICENSE' \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/pid.patch \
    && sed -i '/^from pid\./d; /^def _flux_vae(/,$d' "$root/pid/_src/tokenizers/flux_vae.py" \
    && sed -i '/^from hydra/d; /^from pid\./d; s/L(PidNet)(/dict(/; /^PID_SR4X_V1PT5 =/,$d' "$root/pid/_src/configs/common/defaults/net.py" \
    && rm /tmp/model-sources.env /tmp/pid.tgz /tmp/pid.patch

COPY model-sources.env svg-t2i-inputs.patch ascend910b/svg-t2i.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/svg-t2i && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/KlingTeam/SVG-T2I/tar.gz/$SVG_T2I_REVISION" -o /tmp/svg-t2i.tgz \
    && echo 'b48e3152129f7d76316bd4812b8bd5d1732c04ecc3e9a657dfb503ac7cba3886  /tmp/svg-t2i.tgz' | sha256sum -c - \
    && source="SVG-T2I-$SVG_T2I_REVISION" \
    && tar -xOzf /tmp/svg-t2i.tgz "$source/LICENSE" > "$root/LICENSE" \
    && tar -xzf /tmp/svg-t2i.tgz -C "$root" --strip-components=2 \
        "$source/svg_t2i/sample_svg_t2i.py" "$source/svg_t2i/dinov3" "$source/svg_t2i/ldm" \
        "$source/svg_t2i/models" "$source/svg_t2i/transport" "$source/svg_t2i/util" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/svg-t2i-inputs.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/svg-t2i.patch \
    && ln -s /opt/vbench/fairscale /opt/wan/timm /opt/sd15/numpy* /opt/tianyi/lightningdit/torchdiffeq \
        /opt/tianyi/arm-nss/torchmetrics* /opt/tianyi/arm-nss/lightning_utilities* "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" pytorch-lightning==2.6.0 \
    && rm /tmp/model-sources.env /tmp/svg-t2i.tgz /tmp/svg-t2i-inputs.patch /tmp/svg-t2i.patch

COPY --from=digit_build /opt/tianyi/digit /opt/tianyi/digit
RUN ln -s /opt/tianyi/wam/six.py /opt/tianyi/digit/deps/

ARG MOTIONCRAFTER_REVISION=9cb4e9679f5f34e249945544052464ef46324bc2
COPY motioncrafter-vae.patch ascend910b/motioncrafter.patch /tmp/
RUN root=/opt/tianyi/motioncrafter \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/TencentARC/MotionCrafter/tar.gz/$MOTIONCRAFTER_REVISION" -o /tmp/motioncrafter.tar.gz \
    && echo '48e45ee718f87ca1e8cae10ecd4c264e518d97f9b3ebbbc8f51d2177197bf1a8  /tmp/motioncrafter.tar.gz' | sha256sum -c - \
    && tar xzf /tmp/motioncrafter.tar.gz -C "$root" --strip-components=1 --wildcards '*/motioncrafter/*' '*/LICENSE.txt' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/motioncrafter-vae.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/motioncrafter.patch \
    && rm /tmp/motioncrafter.tar.gz

ARG GENFOCUS_REVISION=54752a13a1357d485fc524b77360183886045f76
RUN set -eu; root=/opt/tianyi/genfocus; mkdir -p "$root/Genfocus/pipeline"; \
    for file in Genfocus/pipeline/flux.py Inference_deblurNet.py LICENSE; do \
        curl -fsSL --retry 5 "https://raw.githubusercontent.com/rayray9999/Genfocus/$GENFOCUS_REVISION/$file" -o "$root/$file"; \
    done; \
    cd "$root"; \
    echo 'be1bf8c7ac831aa84679638172daa6f83ebc8437c627151d2060d98a427b2257  Genfocus/pipeline/flux.py' | sha256sum -c -; \
    echo 'cc01e137d12c8ded88324f5ca1cc43104637ebf07bccccc1ae69bac7b4ce40d9  Inference_deblurNet.py' | sha256sum -c -; \
    echo 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  LICENSE' | sha256sum -c -

ARG LONGLIVE_RAG_REVISION=973884a3cd3ad4b314c3d4ab42274c52e7a0b22a
COPY longlive-rag-inference.patch ascend910b/longlive-rag.patch /tmp/
RUN root=/opt/tianyi/longlive-rag \
    && source="LongLive-RAG-$LONGLIVE_RAG_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/qixinhu11/LongLive-RAG/tar.gz/$LONGLIVE_RAG_REVISION" -o /tmp/longlive-rag.tgz \
    && echo '1c56223393e41b5332f900480a2f6b62c2b61a2f7ef29232c39bba64dfa173bc  /tmp/longlive-rag.tgz' | sha256sum -c - \
    && tar xzf /tmp/longlive-rag.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/inference.py" \
        "$source/ae" "$source/pipeline" "$source/utils" "$source/wan" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/longlive-rag-inference.patch \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/longlive-rag.patch \
    && rm /tmp/longlive-rag.tgz /tmp/longlive-rag-inference.patch /tmp/longlive-rag.patch

ARG NVCOMPOSER_REVISION=41a43ffb1c39585014ea7b0e46749862d2d9a43a
COPY nvcomposer-sdpa.patch ascend910b/nvcomposer.patch /tmp/
RUN root=/opt/tianyi/nvcomposer \
    && source="NVComposer-$NVCOMPOSER_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/TencentARC/NVComposer/tar.gz/$NVCOMPOSER_REVISION" -o /tmp/nvcomposer.tgz \
    && echo 'a355c736ef72914e4419d925843ed19946869db39f5860bc6a8ab35ea5351e69  /tmp/nvcomposer.tgz' | sha256sum -c - \
    && tar xzf /tmp/nvcomposer.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/app.py" "$source/configs/dual_stream/nvcomposer.yaml" \
        "$source/core" "$source/main/evaluation" "$source/utils" \
    && sed -n -e '/^import PIL.Image/,/^from core.models.samplers.ddim /p' \
        -e '/^def compose_data_item(/,/^def parse_to_np_array(/{ /^def parse_to_np_array(/d; p; }' \
        "$root/app.py" > "$root/nvcomposer_views.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/nvcomposer-sdpa.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/nvcomposer.patch \
    && ln -s /opt/tianyi/stablesr-turbo/open_clip /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth \
        /opt/tianyi/ultrashape/pytorch_lightning* /opt/tianyi/ultrashape/lightning_fabric \
        /opt/tianyi/ultrashape/lightning_utilities* /opt/tianyi/diffree/torchmetrics* "$root/" \
    && rm "$root/app.py" /tmp/nvcomposer.tgz /tmp/nvcomposer*.patch

COPY --from=hymotion_renderer /opt/hy-render /opt/tianyi/hy-render
RUN apt-get update && apt-get install -y --no-install-recommends \
        libasound2 libatk-bridge2.0-0 libatk1.0-0 libatspi2.0-0 libcairo2 libcups2 libdrm2 libgbm1 libnspr4 libnss3 \
        libpango-1.0-0 libx11-xcb1 libxcb1 libxcomposite1 libxdamage1 libxfixes3 libxkbcommon0 libxrandr2 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s "$(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" /opt/tianyi/hy-render/bin/ffmpeg

ARG HY_MOTION_REVISION=4e426f5a1021cbcf7f375458c37b840ee7225229
COPY ascend910b/hy-motion.patch /tmp/
RUN root=/opt/tianyi/hy-motion \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/HY-Motion-1.0/tar.gz/$HY_MOTION_REVISION" -o /tmp/hy-motion.tgz \
    && echo '2ae1b3f3f66f6109bd1d1764e1c06796a8d8320cb92a04a686875f8c98459f2c  /tmp/hy-motion.tgz' | sha256sum -c - \
    && tar xzf /tmp/hy-motion.tgz -C "$root" --strip-components=1 --wildcards \
        '*/License.txt' '*/hymotion/*' '*/stats/*' '*/scripts/gradio/static/assets/dump_wooden/*' \
        '*/scripts/gradio/templates/index_wooden_static.html' \
    && cd "$root" \
    && for file in stats/*.npy scripts/gradio/static/assets/dump_wooden/*.bin; do \
        digest=$(sed -n 's/^oid sha256://p' "$file"); \
        curl -fsSL --retry 3 "https://media.githubusercontent.com/media/Tencent-Hunyuan/HY-Motion-1.0/$HY_MOTION_REVISION/$file" -o "$file" \
        && echo "$digest  $file" | sha256sum -c - || exit 1; done \
    && sed -n 's/^d\..*following notice: “\(Tencent HY-MOTION.*\)”.*/\1/p' License.txt > Notice && test -s Notice \
    && patch -l -p1 --fuzz=0 < /tmp/hy-motion.patch \
    && ln -s /opt/tianyi/ultrashape/torchdiffeq . \
    && rm /tmp/hy-motion.tgz /tmp/hy-motion.patch

COPY model-sources.env triposg-inference.patch ascend910b/triposg.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/triposg && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/VAST-AI-Research/TripoSG/tar.gz/$TRIPOSG_REVISION" -o /tmp/triposg.tgz \
    && echo '3d06f11eb795bcabea7863e670e9cea02f96bfc6ec3e6db20e015e5710653682  /tmp/triposg.tgz' | sha256sum -c - \
    && tar xzf /tmp/triposg.tgz -C "$root" --strip-components=1 --wildcards '*/triposg' '*/scripts/image_process.py' '*/LICENSE' '*/NOTICE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/triposg-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/triposg.patch \
    && ln -s /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" opencv-python-headless==4.12.0.88 \
    && rm /tmp/triposg.tgz /tmp/triposg-inference.patch /tmp/triposg.patch /tmp/model-sources.env

COPY model-sources.env partcrafter-inference.patch ascend910b/partcrafter.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/partcrafter && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/wgsxm/PartCrafter/tar.gz/$PARTCRAFTER_REVISION" -o /tmp/partcrafter.tgz \
    && echo 'd7d1cf92c8d642af134f225ab447ff63b3b4784f1516d0c133c41e7cd0e2ccb6  /tmp/partcrafter.tgz' | sha256sum -c - \
    && tar xzf /tmp/partcrafter.tgz -C "$root" --strip-components=1 --wildcards '*/src' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/partcrafter-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/partcrafter.patch \
    && rm /tmp/partcrafter.tgz /tmp/partcrafter-inference.patch /tmp/partcrafter.patch /tmp/model-sources.env

ARG MIDI_3D_REVISION=b6ec9f62532320ff0db671da84381cd60ac1db9b
RUN root=/opt/tianyi/midi-3d && mkdir -p "$root" \
    && source="MIDI-3D-$MIDI_3D_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/VAST-AI-Research/MIDI-3D/tar.gz/$MIDI_3D_REVISION" -o /tmp/midi-3d.tgz \
    && echo 'ec4b7265949549abb0203e2f723eb354bdbd9a51d6afa5434ecb75336a13043e  /tmp/midi-3d.tgz' | sha256sum -c - \
    && tar xzf /tmp/midi-3d.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/midi" \
        "$source/scripts/__init__.py" "$source/scripts/inference_midi.py" \
    && sed -i '/^import gradio as gr$/d; s/torch.cuda.empty_cache()/torch.npu.empty_cache()/' "$root/scripts/inference_midi.py" \
    && sed -i '/^from torch_cluster import fps$/d; /# fps sampling/a\        from torch_cluster import fps' \
        "$root/midi/models/autoencoders/autoencoder_kl_triposg.py" \
    && rm /tmp/midi-3d.tgz

ARG INSTANTMESH_REVISION=08822c52fdc399b93ea00e4fa9e596344ed52ccc
COPY instantmesh-inference.patch ascend910b/instantmesh.patch /tmp/
RUN root=/opt/tianyi/instantmesh && mkdir -p "$root" \
    && source="InstantMesh-$INSTANTMESH_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/TencentARC/InstantMesh/tar.gz/$INSTANTMESH_REVISION" -o /tmp/instantmesh.tgz \
    && echo 'c0eb568a8361b19881c46381769af03773e9a8663d88b22ffa119c8ed104eab7  /tmp/instantmesh.tgz' | sha256sum -c - \
    && tar xzf /tmp/instantmesh.tgz -C "$root" --strip-components=1 "$source/src" "$source/zero123plus" \
        "$source/configs/instant-mesh-large.yaml" "$source/LICENSE" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/instantmesh-inference.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/instantmesh.patch \
    && rm /tmp/instantmesh.tgz /tmp/instantmesh-inference.patch /tmp/instantmesh.patch

RUN mkdir -p /opt/tianyi/mineskin \
    && ln -s /opt/sdxl030/diffusers* /opt/sdxl030/transformers* /opt/sdxl030/tokenizers* /opt/tianyi/mineskin/

COPY --from=pixal3d_build /opt/tianyi/pixal3d /opt/tianyi/pixal3d
COPY ascend910b/pixal3d-conv.py /opt/tianyi/pixal3d/pixal3d/modules/sparse/conv/conv_puretorch.py
COPY ascend910b/pixal3d.patch /tmp/
RUN patch -l -p1 --fuzz=0 -d /opt/tianyi/pixal3d < /tmp/pixal3d.patch && rm /tmp/pixal3d.patch \
    && ln -s /opt/insightface/easydict /opt/wan/timm /opt/tianyi/geoquery/python/plyfile.py /opt/tianyi/pixal3d/

ARG SAT3DGEN_REVISION=70763aff4d9fc5508e67685c906f84d3cebb34fe
RUN root=/opt/tianyi/sat3dgen && mkdir -p "$root" \
    && source="Sat3DGen-$SAT3DGEN_REVISION" \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://codeload.github.com/qianmingduowan/Sat3DGen/tar.gz/$SAT3DGEN_REVISION', '/tmp/sat3dgen.tgz')" \
    && echo 'abe51f5900358c4e37e392b8dbb9c88be7d06783b1b0f8a634287a1fa6cb536e  /tmp/sat3dgen.tgz' | sha256sum -c - \
    && tar xzf /tmp/sat3dgen.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/source" "$source/DSM_processing/calculate_DSM_metric2.py" \
    && sed -i 's/from transformers.modeling_utils import no_init_weights/from transformers.initialization import no_init_weights/' "$root/source/generator.py" \
    && sed -i 's/\.cuda()/\.npu()/g; s/torch\.cuda\./torch.npu./g' "$root/source/generator.py" \
        "$root/source/rendering/point_sampler.py" "$root/source/rendering/sat2density_transform_eg3d.py" \
        "$root/source/rendering/transform_perspective.py" \
    && ln -s /opt/wan/cv2 /opt/wan/timm /opt/insightface/easydict /opt/tianyi/geoquery/python/remotezip* "$root/" \
    && rm /tmp/sat3dgen.tgz

ARG WALA_REVISION=bc2bdd91769e3269b8a51829711082afb5061d22
COPY wala-inference.patch /tmp/wala-inference.patch
COPY ascend910b/wala.patch /tmp/wala.patch
COPY wala-NOTICE /opt/tianyi/wala/NOTICE
RUN root=/opt/tianyi/wala && source="WaLa-$WALA_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/AutodeskAILab/WaLa/tar.gz/$WALA_REVISION" -o /tmp/wala.tgz \
    && tar xzf /tmp/wala.tgz -C "$root" --strip-components=1 "$source/src" "$source/LICENSE.md" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/wala-inference.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/wala.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        pytorch-wavelets==1.3.0 PyWavelets==1.8.0 h5py==3.13.0 fasteners==0.19 backoff==2.2.1 \
    && ln -s /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth /opt/tianyi/ultrashape/pytorch_lightning* \
        /opt/tianyi/ultrashape/lightning_fabric /opt/tianyi/ultrashape/lightning_utilities* \
        /opt/tianyi/ultrashape/torchmetrics* "$root/" \
    && rm /tmp/wala.tgz /tmp/wala*.patch

ARG CRAFTSMAN_REVISION=f87d6a54ef7e818581b1c97a2aa962dc731306a0
COPY craftsman-inference.patch ascend910b/craftsman.patch /tmp/
RUN root=/opt/tianyi/craftsman && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/HKUST-SAIL/CraftsMan3D/tar.gz/$CRAFTSMAN_REVISION" -o /tmp/craftsman.tgz \
    && tar xzf /tmp/craftsman.tgz -C "$root" --strip-components=1 --wildcards '*/craftsman' '*/README.md' \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/craftsman-inference.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/craftsman.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" jaxtyping==0.2.28 typeguard==2.13.3 \
    && ln -s /opt/wan/timm "$root/" \
    && rm /tmp/craftsman.tgz /tmp/craftsman*.patch

ARG LUCIDFUSION_REVISION=b3fc905bbd809f4beb62f230cb013a477e6d163e
RUN root=/opt/tianyi/lucidfusion \
    && source="LucidFusion-$LUCIDFUSION_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/EnVision-Research/LucidFusion/tar.gz/$LUCIDFUSION_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/LICENSE.txt" "$source/data/mv_input_data.py" \
            "$source/models/gs_core/stable_diffusion.py" "$source/options/demo.yaml" "$source/utils/util.py" \
    && sed -i '/^import rembg$/d' "$root/data/mv_input_data.py" \
    && sed -i -e '1i from diffusers.models.attention_processor import AttnProcessor2_0' \
        -e 's/enable_xformers_memory_efficient_attention()/set_attn_processor(AttnProcessor2_0())/' \
        -e '/self.embeddings = torch.load/s/)).to/), map_location="cpu").to/' "$root/models/gs_core/stable_diffusion.py" \
    && ln -s /opt/sd15/numpy* /opt/sd15/cv2 "$root/"

ARG SHAPE_VQVAE_REVISION=b8c6cc05174942cb51944e9b23af951c84fbdc61
RUN root=/opt/tianyi/shape-vqvae \
    && mkdir -p "$root/trellis/models" "$root/trellis/modules" \
    && source="https://raw.githubusercontent.com/JAMESYJL/ShapeLLM-Omni/$SHAPE_VQVAE_REVISION" \
    && for file in LICENSE trellis/models/sparse_structure_vqvae.py trellis/modules/norm.py trellis/modules/spatial.py trellis/modules/utils.py; do \
        curl -fsSL --retry 3 "$source/$file" -o "$root/$file" || exit 1; \
    done \
    && touch "$root/trellis/__init__.py" "$root/trellis/models/__init__.py" "$root/trellis/modules/__init__.py" \
    && sed -i '/^from \.\.modules import sparse as sp$/d; /^    sp\./d' "$root/trellis/modules/utils.py"

ARG GRANITE_WXC_REVISION=a6c4f3165660e93d7d8cb7da2dce6f5e8e9abd80
ARG PRITHVI_WXC_REVISION=79dabfcd17abe77e2d5c696707c0164a04f2ec01
COPY ascend910b/granite-wxc.patch /tmp/
RUN root=/opt/tianyi/granite-wxc \
    && granite="granite-wxc-$GRANITE_WXC_REVISION" \
    && prithvi="Prithvi-WxC-$PRITHVI_WXC_REVISION" \
    && mkdir -p "$root/prithvi" \
    && curl -fsSL --retry 2 "https://codeload.github.com/IBM/granite-wxc/tar.gz/$GRANITE_WXC_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$granite/LICENSE" "$granite/granitewxc" \
    && curl -fsSL --retry 2 "https://codeload.github.com/NASA-IMPACT/Prithvi-WxC/tar.gz/$PRITHVI_WXC_REVISION" \
        | tar xz -C "$root/prithvi" --strip-components=1 "$prithvi/LICENSE" "$prithvi/PrithviWxC" \
    && ln -s prithvi/PrithviWxC "$root/PrithviWxC" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/granite-wxc.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        h5netcdf==1.3.0 h5py==3.11.0 pandas==2.2.3 python-dateutil==2.9.0.post0 \
        pytz==2026.1 tzdata==2026.1 xarray==2024.9.0 \
    && ln -s /opt/tianyi/wam/six.py /opt/sd15/numpy* "$root/" \
    && rm /tmp/granite-wxc.patch

ARG EASYVOLCAP_REVISION=c8410c7d41b813a4fdc08fd38e47a4e5f4046656
COPY ascend910b/easyvolcap.patch /tmp/
RUN apt-get update && apt-get install -y --no-install-recommends libarchive-tools \
    && rm -rf /var/lib/apt/lists/* \
    && root=/opt/tianyi/easyvolcap \
    && source="EasyVolcap-$EASYVOLCAP_REVISION" \
    && mkdir -p "$root/deps" \
    && curl -fsSL --retry 3 "https://codeload.github.com/zju3dv/EasyVolcap/tar.gz/$EASYVOLCAP_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/license" "$source/configs" "$source/easyvolcap" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/easyvolcap.patch \
    && rm /tmp/easyvolcap.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        pdbr==0.9.8 ujson==5.11.0 ruamel.yaml==0.18.16 ruamel.yaml.clib==0.2.15 addict==2.4.0 \
        h5py==3.14.0 yapf==0.40.1 platformdirs==4.11.0 tomli==2.4.1 lpips==0.1.4 \
    && ln -s /opt/tianyi/vggsfm/deps/pycolmap* "$root/deps/" \
    && cd /opt/tianyi/geoquery/python \
    && ln -s "$PWD"/rich "$PWD"/markdown_it "$PWD"/mdurl "$PWD"/pygments "$PWD"/remotezip.py "$root/deps/"

ARG MVSPLAT_REVISION=01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01
COPY mvsplat-inference.patch ascend910b/mvsplat.patch /tmp/
RUN root=/opt/tianyi/mvsplat \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/donydchen/mvsplat/tar.gz/$MVSPLAT_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src' '*/config' '*/assets' '*/LICENSE' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/mvsplat-inference.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/mvsplat.patch \
    && rm /tmp/mvsplat-inference.patch /tmp/mvsplat.patch \
    && sed -i '/^class EvaluationIndexGenerator(/,$d; /import LightningModule/d; /from \.\.visualization/d; /import save_image/d' \
        "$root/src/evaluation/evaluation_index_generator.py" \
    && : > "$root/src/model/encoder/__init__.py" \
    && ln -s /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* /opt/tianyi/vggsfm/deps/hydra "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        e3nn==0.5.6 opt_einsum_fx==0.1.4 opt_einsum==3.4.0 dacite==1.8.1

ARG PIXELSPLAT_REVISION=59d420a409cd0f059366808a9f956001536b55f1
COPY pixelsplat-inference.patch ascend910b/pixelsplat.patch /tmp/
RUN root=/opt/tianyi/pixelsplat \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/dcharatan/pixelsplat/tar.gz/$PIXELSPLAT_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src' '*/config' '*/assets' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/pixelsplat-inference.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/pixelsplat.patch \
    && rm /tmp/pixelsplat-inference.patch /tmp/pixelsplat.patch \
    && sed -i '/^class EvaluationIndexGenerator(/,$d; /import LightningModule/d; /from \.\.visualization/d; /import save_image/d' \
        "$root/src/evaluation/evaluation_index_generator.py" \
    && sed -i '/^from \.visualization/,$d' "$root/src/model/encoder/__init__.py" \
    && ln -s /opt/dino /opt/tianyi/vggsfm/deps/hydra /opt/tianyi/mvsplat/dacite /opt/tianyi/mvsplat/opt_einsum* "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        e3nn==0.5.1 jaxtyping==0.2.31 beartype==0.18.5

# Use the workflow nodes without registering their web interfaces.
COPY install-raena-comfy.sh ascend910b/city96.patch /tmp/
RUN root=/opt/tianyi/raena-comfy \
    && bash /tmp/install-raena-comfy.sh "$root" \
    && sed -i '/SDPA_BACKEND_PRIORITY.insert(0, SDPBackend.CUDNN_ATTENTION)/d' "$root/comfy/ops.py" \
    && cd "$root/custom_nodes/GGUF" \
    && sed -i 's/\r$//' dequant.py \
    && patch -p1 < /tmp/city96.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" gguf==0.17.1 \
    && rm /tmp/install-raena-comfy.sh /tmp/city96.patch \
    && cd "$root/custom_nodes" \
    && rm rgthree/__init__.py \
    && ln -s 42lux/nodes/latent_size_picker.py latent_size_picker.py \
    && { printf 'import torch\nfrom math import atan, pi\n'; \
         sed -n '/^def get_bong_tangent_sigmas(/,/^    return tan_sigmas[[:space:]]*$/p' RES4LYF/sigmas.py; } > bong_tangent.py \
    && grep -q 'return tan_sigmas' bong_tangent.py \
    && sed -i '/^from server import PromptServer/d; /PromptServer.instance/i\            from server import PromptServer' 42lux/nodes/latent_size_picker.py \
    && sed -i '/^from .server.utils_info import get_model_info/d; /asyncio.run(get_model_info/i\      from .server.utils_info import get_model_info' rgthree/py/power_lora_loader.py

ARG TRIPLANEGAUSSIAN_REVISION=e6a4939158bf91fa480c3dbcd295cc928059c607
ARG POINT_E_REVISION=fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f
COPY triplanegaussian-inference.patch point-e-sdf.patch ascend910b/triplanegaussian.patch /tmp/
RUN root=/opt/tianyi/triplanegaussian \
    && mkdir -p "$root/point-e" \
    && curl -fsSL --retry 3 "https://codeload.github.com/VAST-AI-Research/TriplaneGaussian/tar.gz/$TRIPLANEGAUSSIAN_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/tgs' '*/image_preprocess' '*/infer.py' '*/config.yaml' '*/LICENSE' \
    && curl -fsSL --retry 3 "https://codeload.github.com/openai/point-e/tar.gz/$POINT_E_REVISION" \
        | tar xz -C "$root/point-e" --strip-components=1 --wildcards '*/point_e' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/triplanegaussian-inference.patch \
    && patch -p1 --fuzz=0 -d "$root/point-e" < /tmp/point-e-sdf.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/triplanegaussian.patch \
    && rm -rf "$root/point-e/point_e/examples" "$root/tgs/models/snowflake/pointnet2_ops_lib" \
    && ln -s /opt/wan/cv2 /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* \
        /opt/tianyi/craftsman/typeguard* /opt/tianyi/geoquery/python/plyfile.py "$root/"

ARG TRIPOSF_REVISION=b97b749aa5726fb64ceec359a4ef8e61e79279c7
COPY triposf-seed.patch ascend910b/triposf.patch /tmp/
RUN root=/opt/tianyi/triposf \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/VAST-AI-Research/TripoSF/tar.gz/$TRIPOSF_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/triposf/*' '*/configs/TripoSFVAE_1024.yaml' '*/inference.py' '*/misc.py' '*/LICENSE' '*/NOTICE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/triposf-seed.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/triposf.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" open3d-cpu==0.19.0 trimesh==4.6.8 \
    && rm "$root/open3d/__init__.py" \
    && ln -s /opt/sam/numpy /opt/sam/numpy.libs /opt/insightface/easydict /opt/tianyi/geoquery/python/remotezip.py "$root/"

ARG DIRECT3D_S2_REVISION=a1cf235b2881cff04a91900060a9546b40e7ee5d
COPY direct3d-s2-inference.patch ascend910b/direct3d-s2.patch /tmp/
RUN root=/opt/tianyi/direct3d-s2 \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/DreamTechAI/Direct3D-S2/tar.gz/$DIRECT3D_S2_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/direct3d_s2' '*/LICENSE.txt' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/direct3d-s2-inference.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/direct3d-s2.patch

ARG DIP_REVISION=949294f290f2380a7767649f343679e24dab4410
COPY ascend910b/dip.patch /tmp/
RUN root=/opt/tianyi/dip \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NJU-PCALab/DiP/tar.gz/$DIP_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src' \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/dip.patch

ARG SWIFTVR_REVISION=dbec2f993ab5b0abf9a2ae2eae67117d5cadb8a7
COPY ascend910b/swiftvr.patch /tmp/
RUN root=/opt/tianyi/swiftvr \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/H-oliday/SwiftVR/tar.gz/$SWIFTVR_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/swiftvr' '*/LICENSE' \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/swiftvr.patch

# SHARP CoreML uses broadcast views for the three NDC coordinates.
ARG DISTS_REVISION=1267d8cb626c98706db3697422701c56a85ebf2e
ARG SHARP_REVISION=aed6527499ef91cba3b54c18d49a870f25947190
COPY --from=sharp_raster /tmp/composite.so /opt/tianyi/sharp/
RUN root=/opt/tianyi/sharp && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/apple/ml-sharp/tar.gz/$SHARP_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/src/sharp' '*/LICENSE' \
    && cp -al "$root/src" "$root/apple" \
    && sed -i 's/\.repeat(target_shape)/.expand(-1, 3, -1, -1, -1)/g' "$root/src/sharp/models/composer.py" \
    && ln -s /opt/wan/timm "$root/" \
    && mkdir -p "$root/DISTS_pytorch" \
    && release="https://raw.githubusercontent.com/dingkeyan93/DISTS/$DISTS_REVISION" \
    && curl -fsSL --retry 3 "$release/LICENSE" -o "$root/DISTS_LICENSE" \
    && curl -fsSL --retry 3 "$release/DISTS_pytorch/__init__.py" -o "$root/DISTS_pytorch/__init__.py" \
    && curl -fsSL --retry 3 "$release/DISTS_pytorch/DISTS_pt.py" -o "$root/DISTS_pytorch/DISTS_pt.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        plyfile==1.1.5 pillow-heif==1.8.0 lpips==0.1.4

ARG ASSET_HARVESTER_REVISION=fc581868172b284ca50a1fa70825e73769791713
COPY asset-harvester-inference.patch ascend910b/asset-harvester.patch /tmp/
COPY --from=asset_harvester_raster /tmp/raster.so /opt/tianyi/asset-harvester/
RUN root=/opt/tianyi/asset-harvester \
    && source="asset-harvester-$ASSET_HARVESTER_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVIDIA/asset-harvester/tar.gz/$ASSET_HARVESTER_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/LICENSE.txt" "$source/THIRD_PARTY_LICENSE.txt" \
            "$source/asset_harvester" "$source/run_inference.py" "$source/benchmark/utils.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/asset-harvester-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/asset-harvester.patch \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/wan/timm "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" roma==1.6.1 \
    && rm /tmp/asset-harvester*.patch

ARG SPATIALGEN_REVISION=b941f7883139197d3177ce6d3fc33555bd98da49
COPY spatialgen-inference.patch ascend910b/spatialgen.patch /tmp/
COPY --from=spatialgen_raster /tmp/pytorch3d /opt/tianyi/spatialgen/pytorch3d
RUN root=/opt/tianyi/spatialgen \
    && source="SpatialGen-$SPATIALGEN_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/manycore-research/SpatialGen/tar.gz/$SPATIALGEN_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/LICENSE" "$source/src" \
            "$source/configs/test_spatialgen_sd21.yaml" "$source/diffusers_spatialgen" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/spatialgen-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/spatialgen.patch \
    && ln -s /workspace/tianyi/platforms/Ascend_910B/spatialgen_1_0/rasterizer.py "$root/pytorch3d/_C.py" \
    && ln -s /opt/tianyi/triposf/open3d /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* \
        /opt/tianyi/craftsman/typeguard* "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" iopath==0.1.10 portalocker==4.5.0 \
    && rm /tmp/spatialgen*.patch

ARG CHARACTERGEN_REVISION=f329a835dbd5003060a5653eafd83d4d8868b043
COPY charactergen-diffusers024.patch ascend910b/charactergen.patch /tmp/
COPY --chmod=755 ascend910b/charactergen-views /usr/local/bin/charactergen-views
RUN root=/opt/tianyi/character-gen && mkdir -p "$root" \
    && source="CharacterGen-$CHARACTERGEN_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/zjp-shadow/CharacterGen/tar.gz/$CHARACTERGEN_REVISION" \
        | tar -xz -C "$root" --strip-components=1 \
            "$source/LICENSE" "$source/2D_Stage/tuneavideo" "$source/2D_Stage/configs/infer.yaml" \
            "$source/2D_Stage/material/pose.json" "$source/2D_Stage/material/pose0.png" "$source/2D_Stage/material/pose1.png" \
            "$source/2D_Stage/material/pose2.png" "$source/2D_Stage/material/pose3.png" \
            "$source/3D_Stage/lrm" "$source/3D_Stage/configs/infer.yaml" \
            "$source/3D_Stage/load/tets/256_tets.npz" "$source/3D_Stage/material/meta.json" \
    && find "$root" -name '*.py' -exec sed -i 's/\r$//' {} + \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/charactergen.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/diffusers" diffusers==0.24.0 \
    && patch --fuzz=0 -p1 -d "$root/diffusers" < /tmp/charactergen-diffusers024.patch \
    && ln -s /opt/wan/timm /opt/wan/cv2 /opt/wan/imageio /opt/tianyi/zipmo/jaxtyping* /opt/tianyi/zipmo/wadler_lindig* \
        /opt/tianyi/ultrashape/lightning_fabric /opt/tianyi/ultrashape/pytorch_lightning* \
        /opt/tianyi/arm-nss/torchmetrics* /opt/tianyi/arm-nss/lightning_utilities* "$root/" \
    && rm /tmp/charactergen*.patch

COPY --from=ursa_noise /tmp/ursa-exponential.so /opt/tianyi/ursa/
COPY video-sources.env ascend910b/ursa.patch /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/ursa \
    && curl -fsSL --retry 3 "https://codeload.github.com/baaivision/URSA/tar.gz/$URSA_REVISION" \
        | tar -xz --strip-components=1 -C "$root" "URSA-$URSA_REVISION/diffnext" "URSA-$URSA_REVISION/LICENSE" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/ursa.patch \
    && ln -s /opt/wan/imageio* /opt/wan/cv2 /opt/wan/timm* "$root/" \
    && rm /tmp/video-sources.env /tmp/ursa.patch

ARG OPEN_SORA_PLAN_V13_REVISION=c41050ae06ef35dd9da531d29431dbea6e53a9d9
COPY open-sora-plan-v13.patch ascend910b/open-sora-plan.patch /tmp/
RUN root=/opt/tianyi/open-sora-plan-v13 && source="Open-Sora-Plan-$OPEN_SORA_PLAN_V13_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/PKU-YuanGroup/Open-Sora-Plan/tar.gz/$OPEN_SORA_PLAN_V13_REVISION" \
        | tar -xz --strip-components=1 -C "$root" "$source/LICENSE" "$source/opensora" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/open-sora-plan-v13.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/open-sora-plan.patch \
    && ln -s /opt/flux/sentencepiece* "$root/" \
    && rm /tmp/open-sora-plan-v13.patch /tmp/open-sora-plan.patch

ARG LINUM_V2_REVISION=298b1bb9186b5b9ff60331ee44de746734a79075
COPY linum-v2-decode-offload.patch ascend910b/linum-v2.patch /tmp/
RUN root=/opt/tianyi/linum-v2 && source="linum-v2-$LINUM_V2_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Linum-AI/linum-v2/tar.gz/$LINUM_V2_REVISION" \
        | tar -xz --strip-components=1 -C "$root" "$source/LICENSE" "$source/linum_v2" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/linum-v2-decode-offload.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/linum-v2.patch \
    && ln -s /opt/flux/sentencepiece* "$root/" \
    && rm /tmp/linum-v2-decode-offload.patch /tmp/linum-v2.patch

ARG ROSE_REVISION=6be41c5420bf331c6d491277d5a6feaf9b3a779a
COPY ascend910b/rose.patch /tmp/
RUN root=/opt/tianyi/rose && source="ROSE-$ROSE_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Kunbyte-AI/ROSE/tar.gz/$ROSE_REVISION" \
        | tar -xz --strip-components=1 -C "$root" "$source/LICENSE" "$source/rose" "$source/configs/wan2.1/wan_civitai.yaml" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/rose.patch \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth /opt/flux/sentencepiece* \
        /opt/tianyi/lbm/src/lpips "$root/" \
    && rm /tmp/rose.patch

FROM python:3.10.20-slim-bookworm AS musev_source
RUN apt-get update && apt-get install -y --no-install-recommends git curl
COPY install-musev.sh /tmp/
RUN bash /tmp/install-musev.sh

FROM philox AS magictime_dropout
COPY ascend910b/magictime-dropout.cpp /tmp/dropout.cpp
RUN g++ -O3 -std=c++17 -fPIC -shared -fopenmp /tmp/dropout.cpp -o /tmp/dropout.so

FROM ascend_runtime AS ascend_adapters
ARG CAUSVID_REVISION=adb6a5ecd07666b4d0290042915c8406e6d5ce22
RUN --mount=type=bind,source=ascend910b/causvid.patch,target=/tmp/causvid.patch \
    root=/opt/adapters/causvid && mkdir -p "$root" \
    && source="CausVid-$CAUSVID_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/tianweiy/CausVid/tar.gz/$CAUSVID_REVISION" -o /tmp/causvid.tgz \
    && echo '73b04be21c60bbc5840b387056cae90f12694c92b07ab37c17f262fb4e6b8b12  /tmp/causvid.tgz' | sha256sum -c - \
    && wan="$source/causvid/models/wan" \
    && tar -xzf /tmp/causvid.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE.md" "$source/configs/wan_causal_dmd.yaml" \
        "$source/causvid/scheduler.py" "$source/causvid/models/__init__.py" \
        "$source/causvid/models/model_interface.py" "$wan/__init__.py" "$wan/causal_inference.py" \
        "$wan/causal_model.py" "$wan/flow_match.py" "$wan/wan_wrapper.py" \
        "$wan/wan_base/modules/model.py" "$wan/wan_base/modules/vae.py" \
        "$wan/wan_base/modules/t5.py" "$wan/wan_base/modules/tokenizers.py" \
    && rm /tmp/causvid.tgz \
    && cd "$root/causvid/models" \
    && sed -i '/^from causvid.bidirectional/d; /sdxl/d; /^from transformers/d; /^PIPELINE_NAME_TO_CLASS/,$d' __init__.py \
    && touch wan/wan_base/__init__.py wan/wan_base/modules/__init__.py \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/causvid.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" omegaconf==2.3.1

# IDM-VTON ships a local pipeline. Diffusers 0.25.1 imports the removed
# cached_download helper for GitHub community pipelines.
RUN root=/opt/adapters/idm-vton \
    && python -m pip install --no-cache-dir --no-deps --target "$root" diffusers==0.25.1 \
    && sed -i -e 's/import cached_download, hf_hub_download/import hf_hub_download/' \
        -e '/^        available_versions = get_diffusers_versions()/,/^    else:$/c\        raise ValueError("IDM-VTON requires its local pipeline")\n    else:' \
        "$root/diffusers/utils/dynamic_modules_utils.py"

RUN --mount=type=bind,source=model-sources.env,target=/tmp/model-sources.env \
    . /tmp/model-sources.env \
    && root=/opt/adapters/twinflow && mkdir -p "$root" \
    && source="TwinFlow-$TWINFLOW_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/inclusionAI/TwinFlow/tar.gz/$TWINFLOW_REVISION" -o /tmp/twinflow.tgz \
    && echo 'fe2e83a1f0230d3f70e80b62793f4bd78f36cd3e02cf03d9f8c72734ce628611  /tmp/twinflow.tgz' | sha256sum -c - \
    && tar -xzf /tmp/twinflow.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/src/services/tools.py" \
        "$source/diffusers_patch/z_image/modeling_z_image.py" \
        "$source/diffusers_patch/z_image/transformer_z_image.py" \
    && sed -i 's/\.cuda()/.to(self.device)/g' "$root/diffusers_patch/z_image/modeling_z_image.py" \
    && rm /tmp/twinflow.tgz

ARG ONLYFLOW_REVISION=d7f323e37b68be078eb744ee9dd427d3c10e9af4
RUN --mount=type=bind,source=onlyflow-freenoise.patch,target=/tmp/onlyflow-freenoise.patch \
    root=/opt/adapters/onlyflow && mkdir -p "$root" \
    && source="OnlyFlow-$ONLYFLOW_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/obvious-research/OnlyFlow/tar.gz/$ONLYFLOW_REVISION" -o /tmp/onlyflow.tgz \
    && echo '91a0e83a7870df7b7b2593d8e5f4d02af2a9d7daebb5d3b46ef0b3080579fae1  /tmp/onlyflow.tgz' | sha256sum -c - \
    && tar -xzf /tmp/onlyflow.tgz --strip-components=1 -C "$root" \
        "$source/onlyflow" "$source/tools/optical_flow.py" "$source/LICENSE.txt" \
    && cp -a /opt/sd1/diffusers "$root/diffusers" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/onlyflow-freenoise.patch \
    && rm /tmp/onlyflow.tgz

RUN --mount=type=bind,source=video-sources.env,target=/tmp/video-sources.env \
    --mount=type=bind,source=ascend910b/bernini.patch,target=/tmp/bernini.patch \
    . /tmp/video-sources.env && root=/opt/adapters/bernini && mkdir -p "$root" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/bytedance/Bernini/tar.gz/$BERNINI_RENDERER_REVISION" -o /tmp/bernini.tgz \
    && echo 'fb0aeb262423cae53c754a9da756b53eb2272406073966a4ae916ce94b9db0da  /tmp/bernini.tgz' | sha256sum -c - \
    && tar -xzf /tmp/bernini.tgz --strip-components=1 -C "$root" \
        "Bernini-$BERNINI_RENDERER_REVISION/bernini" "Bernini-$BERNINI_RENDERER_REVISION/LICENSE" \
    && mv "$root/LICENSE" "$root/LICENSE.bernini" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/ByteDance-Seed/VeOmni/tar.gz/$BERNINI_VEOMNI_REVISION" -o /tmp/veomni.tgz \
    && echo '5f34104d02e6377ac208465c38a4cc5cafe8fe2fa46a6abf1d6966419d5a9975  /tmp/veomni.tgz' | sha256sum -c - \
    && tar -xzf /tmp/veomni.tgz --strip-components=1 -C "$root" \
        "VeOmni-$BERNINI_VEOMNI_REVISION/veomni" "VeOmni-$BERNINI_VEOMNI_REVISION/LICENSE" \
    && mv "$root/LICENSE" "$root/LICENSE.veomni" \
    && rm /tmp/bernini.tgz /tmp/veomni.tgz \
    && ln -s /opt/tianyi/spatialedit/tokenizers* /opt/tianyi/spatialedit/huggingface_hub* \
        /opt/flux/peft* /opt/flux/sentencepiece* /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && cd "$root/bernini" \
    && sed -i 's/torch\.cuda\.empty_cache()/torch.npu.empty_cache()/g' pipeline.py models/renderer.py models/wan_diffusion.py \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/bernini.patch

RUN root=/opt/adapters/bernini-mlx \
    && python -m pip install --no-cache-dir --no-deps --target "$root" transformers==4.57.3 diffusers==0.35.2 \
    && ln -s /opt/libreflux/accelerate* "$root/"

RUN --mount=type=bind,source=ascend910b/bernini-t2i.patch,target=/tmp/bernini-t2i.patch \
    root=/opt/adapters/bernini-t2i && mkdir -p "$root" \
    && cp -a /opt/adapters/bernini/bernini "$root/" \
    && ln -sr /opt/adapters/bernini-mlx/transformers* "$root/" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/bernini-t2i.patch

ARG VOID_REVISION=e3914f8f551dd4b880661991fd6b28cd1699a97a
RUN --mount=type=bind,source=void-pass1.patch,target=/tmp/void-pass1.patch \
    root=/opt/adapters/void && mkdir -p "$root" \
    && source="void-model-$VOID_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/netflix/void-model/tar.gz/$VOID_REVISION" -o /tmp/void.tgz \
    && echo '24db7a20408fc990474c338975730b5f1d84e66509c447518632c88635b331ed  /tmp/void.tgz' | sha256sum -c - \
    && tar -xzf /tmp/void.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/config/quadmask_cogvideox.py" "$source/inference/cogvideox_fun/predict_v2v.py" "$source/videox_fun" \
    && rm /tmp/void.tgz \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/void-pass1.patch \
    && sed -i '/^from videox_fun.dist import set_multi_gpus_devices/d; s/device = set_multi_gpus_devices(.*)/device = "npu:0"/' \
        "$root/inference/cogvideox_fun/predict_v2v.py" \
    && sed -i '/^from videox_fun.data.dataset_image_video import get_random_mask/d; /input_mask = get_random_mask/i\    from videox_fun.data.dataset_image_video import get_random_mask' \
        "$root/videox_fun/utils/utils.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        ml-collections==1.1.0 absl-py==2.3.1 loguru==0.7.3 mediapy==1.2.6 beautifulsoup4==4.12.3 soupsieve==2.6 \
    && sed -i '/^import IPython.display$/d; /^def _display_html(/a\  import IPython.display' "$root/mediapy/__init__.py" \
    && mkdir -p "$root/bin" \
    && ln -s "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$root/bin/ffmpeg" \
    && ln -s /opt/wan/cv2 /opt/wan/timm /opt/wan/imageio /opt/tianyi/spatialedit/tokenizers* "$root/"

ARG LONGVIE2_REVISION=8740d2ee07245556750735193e0149dcd4d989f0
RUN --mount=type=bind,source=longvie2-a100.patch,target=/tmp/longvie2-a100.patch \
    --mount=type=bind,source=ascend910b/longvie2.patch,target=/tmp/longvie2.patch \
    root=/opt/adapters/longvie2 && mkdir -p "$root" \
    && source="LongVie-$LONGVIE2_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/Vchitect/LongVie/tar.gz/$LONGVIE2_REVISION" -o /tmp/longvie.tgz \
    && echo '5984fb090b16d843c817d1c99fc300207cc23537d26905b675258e67ba4ccde1  /tmp/longvie.tgz' | sha256sum -c - \
    && tar -xzf /tmp/longvie.tgz --strip-components=1 -C "$root" \
        "$source/diffsynth" "$source/utils/models/vda" "$source/README.md" \
    && rm /tmp/longvie.tgz \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/longvie2-a100.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/longvie2.patch \
    && ln -s /opt/insightface/easydict /opt/comfy/sentencepiece* /opt/pixart/ftfy /opt/pixart/wcwidth "$root/"

ARG MAGICTIME_REVISION=3b8f6bdad9b02a96da828cde9d242267538faa8b
COPY --from=magictime_dropout /tmp/dropout.so /opt/adapters/magictime/
RUN --mount=type=bind,source=magictime/text-encoder.patch,target=/tmp/text-encoder.patch \
    --mount=type=bind,source=ascend910b/magictime-motion.patch,target=/tmp/magictime-motion.patch \
    root=/opt/adapters/magictime && source="MagicTime-$MAGICTIME_REVISION" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/PKU-YuanGroup/MagicTime/tar.gz/$MAGICTIME_REVISION" -o /tmp/magictime.tgz \
    && echo '3108d65fcb267ba49f16ee00bfc52d3cc22828caa9c2bff8eded4ce1678fba60  /tmp/magictime.tgz' | sha256sum -c - \
    && tar -xzf /tmp/magictime.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/utils" "$source/sample_configs/RcnzCartoon.yaml" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/text-encoder.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/magictime-motion.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        ms-swift==2.0.0 diffusers==0.11.1 transformers==4.38.2 tokenizers==0.15.2 \
        huggingface-hub==0.25.2 peft==0.9.0 accelerate==0.28.0 \
        nltk==3.9.2 rouge==1.0.1 joblib==1.5.3 tensorboard==2.21.0 absl-py==2.3.1 \
    && cd "$root/deps" \
    && sed -i 's/from modelscope import AutoTokenizer/from transformers import AutoTokenizer/' \
        swift/tuners/rome/compute_u.py swift/tuners/rome/compute_v.py swift/tuners/rome/repr_tools.py \
    && for name in pandas pytz tzdata dateutil six.py; do ln -s "/opt/tianyi/digit/deps/$name" .; done

ARG TRELLIS_TEXT_REVISION=442aa1e1afb9014e80681d3bf604e8d728a86ee7
ARG TRELLIS_FLEXICUBES_REVISION=815e075a2a400d06c48d94c347674344ed6ae5c5
RUN --mount=type=bind,source=trellis-text-inference.patch,target=/tmp/trellis-text-inference.patch \
    --mount=type=bind,source=ascend910b/trellis.patch,target=/tmp/trellis.patch \
    root=/opt/adapters/trellis-text && mesh="$root/trellis/representations/mesh/flexicubes" \
    && src="TRELLIS-$TRELLIS_TEXT_REVISION" && flex="FlexiCubes-$TRELLIS_FLEXICUBES_REVISION" \
    && mkdir -p "$mesh" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/microsoft/TRELLIS/tar.gz/$TRELLIS_TEXT_REVISION" -o /tmp/trellis.tgz \
    && echo '63bb28b6eee2e47c1ffb40c563646a0be3331c7c435014571a37b02f4bc2d86d  /tmp/trellis.tgz' | sha256sum -c - \
    && tar -xzf /tmp/trellis.tgz -C "$root" --strip-components=1 "$src/trellis" "$src/LICENSE" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/MaxtirError/FlexiCubes/tar.gz/$TRELLIS_FLEXICUBES_REVISION" -o /tmp/flex.tgz \
    && echo 'a42d0f391e5df12062686b8807b3f315d39ee6c087f90f382236657a664e1dbd  /tmp/flex.tgz' | sha256sum -c - \
    && tar -xzf /tmp/flex.tgz -C "$mesh" --strip-components=1 "$flex/flexicubes.py" "$flex/tables.py" "$flex/LICENSE.txt" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/trellis-text-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/trellis.patch \
    && ln -s /opt/insightface/easydict "$root/"

RUN python -m pip install --no-cache-dir --no-deps --target /opt/adapters/sparsectrl \
        imageio==2.35.1 imageio-ffmpeg==0.5.1 pillow==10.4.0

RUN root=/opt/adapters/consisid \
    && python -m pip install --no-cache-dir --no-deps --target "$root" consisid-eva-clip==1.0.2 \
    && ln -s /opt/tianyi/arc2face/facexlib* /opt/tianyi/arc2face/filterpy /opt/flux/peft* \
        /opt/insightface/insightface /opt/insightface/easydict /opt/insightface/prettytable \
        /opt/comfy/sentencepiece* "$root/"

ARG HUNYUAN3D_OMNI_REVISION=4d47c0cc2bd0c4281963a7314ab330a5af36bfa8
RUN --mount=type=bind,source=hunyuan3d-omni-checkpoints.patch,target=/tmp/hunyuan3d-omni-checkpoints.patch \
    root=/opt/adapters/hunyuan3d-omni && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-Omni/tar.gz/$HUNYUAN3D_OMNI_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/hy3dshape/*' '*/License.txt' '*/Notice.txt' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/hunyuan3d-omni-checkpoints.patch \
    && ln -s /opt/wan/timm "$root/"

ARG STABLE_ANIMATOR_REVISION=020e7f23a768410e0183ce943397d96a609f4ec1
RUN --mount=type=bind,source=stable-animator-model-paths.patch,target=/tmp/model-paths.patch \
    --mount=type=bind,source=ascend910b/stable-animator.patch,target=/tmp/animator.patch \
    root=/opt/adapters/stable-animator \
    && url="https://raw.githubusercontent.com/Francis-Rings/StableAnimator/$STABLE_ANIMATOR_REVISION" \
    && mkdir -p "$root/animation/modules" "$root/animation/pipelines" \
    && cd "$root" \
    && for file in LICENSE animation/__init__.py animation/pipelines/inference_pipeline_animation.py \
        animation/modules/__init__.py animation/modules/attention_processor.py animation/modules/attention_processor_normalized.py \
        animation/modules/face_model.py animation/modules/id_encoder.py animation/modules/pose_net.py \
        animation/modules/transformer_temporal.py animation/modules/unet.py animation/modules/unet_3d_blocks.py; do \
        curl -fsSL --retry 4 "$url/$file" -o "$file" || exit 1; \
    done \
    && sed -i 's/\r$//' animation/modules/*.py animation/pipelines/*.py \
    && patch -p1 --fuzz=0 < /tmp/model-paths.patch \
    && patch -p1 --fuzz=0 < /tmp/animator.patch \
    && ln -s /opt/tianyi/arc2face/facexlib /opt/tianyi/arc2face/filterpy "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" onnxruntime-gpu==1.20.2 \
    && rm onnxruntime/capi/libonnxruntime_providers_cuda.so onnxruntime/capi/libonnxruntime_providers_tensorrt.so

RUN ln -s /opt/wan/cv2 /opt/wan/imageio /opt/wan/imageio-*.dist-info /opt/wan/timm /opt/adapters/stable-animator/

ARG COINTERACT_REVISION=8858e65e93d68f59c1bbb384720e4ff250b1b978
RUN --mount=type=bind,source=cointeract-cpu-offload.patch,target=/tmp/cointeract-cpu-offload.patch \
    --mount=type=bind,source=ascend910b/cointeract.patch,target=/tmp/cointeract.patch \
    root=/opt/adapters/cointeract/source && mkdir -p "$root" \
    && source="CoInteract-$COINTERACT_REVISION" \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "https://codeload.github.com/luoxyhappy/CoInteract/tar.gz/$COINTERACT_REVISION" -o /tmp/cointeract.tgz \
    && echo "33fedd610eb9e937276ef39d6c5587d9b17be46759893d4211d4f02c5db4960f  /tmp/cointeract.tgz" | sha256sum -c - \
    && tar -xzf /tmp/cointeract.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/diffsynth" "$source/batch_infer.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/cointeract-cpu-offload.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/cointeract.patch \
    && rm /tmp/cointeract.tgz

ARG HUNYUAN3D1_REVISION=454284503670312d4e06f6251c9be2f9f6d0fae7
RUN --mount=type=bind,source=hunyuan3d1-inference.patch,target=/tmp/hunyuan3d1-inference.patch \
    --mount=type=bind,source=ascend910b/hunyuan3d1.patch,target=/tmp/hunyuan3d1.patch \
    root=/opt/adapters/hunyuan3d1 && mkdir -p "$root" \
    && source="Hunyuan3D-1-$HUNYUAN3D1_REVISION" \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "https://codeload.github.com/Tencent/Hunyuan3D-1/tar.gz/$HUNYUAN3D1_REVISION" -o /tmp/hunyuan3d1.tgz \
    && echo "b1035f8408cccc107ca90c4a09ae9be0cb3997ee2fc01a18c5099d564fff84f4  /tmp/hunyuan3d1.tgz" | sha256sum -c - \
    && tar -xzf /tmp/hunyuan3d1.tgz -C "$root" --strip-components=1 \
        "$source/infer" "$source/mvd" "$source/svrm" "$source/LICENSE.txt" "$source/Notice" \
    && printf '\n%s\n' 'Tencent Hunyuan is licensed under the Tencent Hunyuan Non-Commercial License Agreement, Copyright © 2024 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate.' >> "$root/Notice" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/hunyuan3d1-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/hunyuan3d1.patch \
    && rm /tmp/hunyuan3d1.tgz

ARG SV3D_REVISION=e8cd657656fa5d61688191730d0e03242bf4ed44
RUN --mount=type=bind,source=sv3d-a100.patch,target=/tmp/sv3d-a100.patch \
    --mount=type=bind,source=ascend910b/sv3d.patch,target=/tmp/sv3d.patch \
    root=/opt/adapters/sv3d && mkdir -p "$root" \
    && source="generative-models-$SV3D_REVISION" \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "https://codeload.github.com/Stability-AI/generative-models/tar.gz/$SV3D_REVISION" -o /tmp/sv3d.tgz \
    && echo "a6a35a8e217871c67132705fecf8b90bfed5ca438ff9bcb13abca11a15376d28  /tmp/sv3d.tgz" | sha256sum -c - \
    && tar -xzf /tmp/sv3d.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE-CODE" "$source/model_licenses" "$source/sgm" \
        "$source/scripts/sampling/simple_video_sample.py" "$source/scripts/sampling/configs" "$source/scripts/util/detection" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sv3d-a100.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/sv3d.patch \
    && rm /tmp/sv3d.tgz \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        pytorch-lightning==2.0.1 lightning-fabric==2.0.1 lightning-utilities==0.8.0 \
        torchmetrics==1.4.3 fire==0.5.0 termcolor==2.5.0 \
    && ln -s /opt/tianyi/stablesr-turbo/open_clip /opt/tianyi/stablesr-turbo/open_clip_torch-2.20.0.dist-info "$root/deps/"

ARG COGVIDEOX_CANNY_REVISION=e21a4a3407eee8f372373fa1593297d7526caeeb
RUN root=/opt/adapters/cogvideox-canny && mkdir -p "$root" \
    && source="cogvideox-controlnet-$COGVIDEOX_CANNY_REVISION" \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "https://codeload.github.com/TheDenk/cogvideox-controlnet/tar.gz/$COGVIDEOX_CANNY_REVISION" -o /tmp/cogvideox-canny.tgz \
    && echo "acaf03a0c60f2e274483fe35da01adee1fae9b45969e04ff986b8f308c09cc3b  /tmp/cogvideox-canny.tgz" | sha256sum -c - \
    && tar -xzf /tmp/cogvideox-canny.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/cogvideo_controlnet.py" "$source/cogvideo_transformer.py" "$source/controlnet_pipeline.py" \
    && sed -i "s/device='cuda'/device='npu:0'/" "$root/controlnet_pipeline.py" \
    && rm /tmp/cogvideox-canny.tgz

ARG UNIPIC_REV=bcc165499b8fab6a87b97d7c9ba36276bab44564
RUN root=/opt/adapters/unipic && mkdir -p "$root/unipicv2" \
    && raw="https://raw.githubusercontent.com/SkyworkAI/UniPic/$UNIPIC_REV" \
    && for module in pipeline_stable_diffusion_3_kontext transformer_sd3_kontext; do \
        curl -fsSL --http1.1 --retry 3 --retry-all-errors "$raw/UniPic-2/unipicv2/$module.py" -o "$root/unipicv2/$module.py" || exit 1; \
    done \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "$raw/LICENSE" -o "$root/unipicv2/LICENSE" \
    && curl -fsSL --http1.1 --retry 3 --retry-all-errors "$raw/UniPic-2/NOTICE" -o "$root/unipicv2/NOTICE" \
    && ln -s /opt/tianyi/nextstep/transformers /opt/tianyi/nextstep/transformers-4.55.0.dist-info "$root/"

ARG DIFFUSION_AS_SHADER_REVISION=81890a7594976b5cba6da525dfacc014243486a6
ARG MOGE_V1_REVISION=a8c37341bc0325ca99b9d57981cc3bb2bd3e255b
ARG MOGE_UTILS3D_REVISION=3913c65d81e05e47b9f367250cf8c0f7462a0900
RUN --mount=type=bind,source=diffusion-as-shader-i2v.patch,target=/tmp/a100.patch \
    --mount=type=bind,source=ascend910b/diffusion-as-shader.patch,target=/tmp/ascend.patch \
    root=/opt/adapters/diffusion-as-shader \
    && mkdir -p "$root/models" "$root/licenses" \
    && raw="https://raw.githubusercontent.com/IGL-HKUST/DiffusionAsShader/$DIFFUSION_AS_SHADER_REVISION" \
    && for name in pipelines cogvideox_tracking; do \
        curl -fsSL --http1.1 --retry 4 --retry-all-errors "$raw/models/$name.py" -o "$root/models/$name.py" || exit 1; \
    done \
    && curl -fsSL --http1.1 --retry 4 --retry-all-errors "$raw/LICENSE" -o "$root/licenses/DiffusionAsShader.txt" \
    && curl -fsSL --http1.1 --retry 4 --retry-all-errors "https://codeload.github.com/microsoft/MoGe/tar.gz/$MOGE_V1_REVISION" -o /tmp/moge.tgz \
    && echo '406f4a26a6ec9996da92fcd0856db8f92d237de46ca20f0ff55a40d7e51649ae  /tmp/moge.tgz' | sha256sum -c - \
    && tar -xzf /tmp/moge.tgz -C "$root" --strip-components=1 --wildcards '*/moge' '*/LICENSE' \
    && mv "$root/LICENSE" "$root/licenses/MoGe.txt" \
    && curl -fsSL --http1.1 --retry 4 --retry-all-errors "https://codeload.github.com/EasternJournalist/utils3d/tar.gz/$MOGE_UTILS3D_REVISION" -o /tmp/utils3d.tgz \
    && echo 'ac388ef63ecd424a1a870099a985bd14f3d5ab4fab9b22609060c52ceb05d900  /tmp/utils3d.tgz' | sha256sum -c - \
    && tar -xzf /tmp/utils3d.tgz -C "$root" --strip-components=1 --wildcards '*/utils3d' '*/LICENSE' \
    && mv "$root/LICENSE" "$root/licenses/utils3d.txt" \
    && rm /tmp/moge.tgz /tmp/utils3d.tgz \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/a100.patch \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/ascend.patch

ARG COSMOS_H_SURGICAL_REVISION=4f1d80a9c41682ee16e7e5361484b7a2deeb6d02
# Keep the Open-H entry point, transforms and inference layers without Megatron or CUDA training backends.
RUN --mount=type=bind,source=ascend910b/cosmos-h-surgical.patch,target=/tmp/ascend.patch \
    root=/opt/adapters/cosmos-h-surgical \
    && base=cosmos_predict2/_src/predict2 \
    && mkdir -p "$root" /tmp/cosmos-h \
    && curl -fsSL --http1.1 --retry 4 --retry-all-errors "https://codeload.github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator/tar.gz/$COSMOS_H_SURGICAL_REVISION" -o /tmp/cosmos-h.tgz \
    && echo '89e911f419580864fbba913701fed69afc5fdf4785947c14dc239c710ce0486b  /tmp/cosmos-h.tgz' | sha256sum -c - \
    && tar -xzf /tmp/cosmos-h.tgz -C /tmp/cosmos-h --strip-components=1 \
    && (cd /tmp/cosmos-h && cp -r --parents LICENSE LICENSE.weights $base/action/datasets/gr00t_dreams \
        $base/action/inference/inference_open_h.py $base/action/networks/action_conditioned_minimal_v1_lvg_dit.py \
        $base/networks/minimal_v4_dit.py $base/models/fm_solvers_unipc.py $base/tokenizers/wan2pt1.py "$root") \
    && rm -rf /tmp/cosmos-h /tmp/cosmos-h.tgz \
    && src="$root/cosmos_predict2/_src/predict2" \
    && sed -i 's/\r$//' "$src/action/inference/inference_open_h.py" \
    && sed -i '/^from megatron.core/,/^CACHE_T =/{ /^CACHE_T =/!d; }; /^def _video_vae(/,$d' "$src/tokenizers/wan2pt1.py" \
    && sed -i -e '/^from cosmos_predict2.*utils.kv_cache/,/^import numpy/{ /^import numpy/!d; }' \
        -e '/^from torch.distributed\._composable/,/^VideoSize =/{ /^VideoSize =/!d; }' \
        -e '/^def flex_attention_op(/,/^class Attention(/{ /^class Attention(/!d; }' \
        -e '/^class I2VCrossAttention(/,/^class VideoPositionEmb(/{ /^class VideoPositionEmb(/!d; }' \
        -e '/^    def enable_selective_checkpoint(/,$d' "$src/networks/minimal_v4_dit.py" \
    && sed -i '/^class ActionConditionedMinimalV1LVGDiT(/,/^class ActionChunkConditionedMinimalV1LVGDiT(/{ /^class ActionChunkConditionedMinimalV1LVGDiT(/!d; }' "$src/action/networks/action_conditioned_minimal_v1_lvg_dit.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/ascend.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        mediapy==1.2.4 pyarrow==22.0.0 pandas==2.3.3 loguru==0.7.3 tqdm==4.70.1 \
        albumentations==2.0.8 albucore==0.0.24 simsimd==6.5.3 stringzilla==3.12.6 \
        pydantic==2.14.1 pydantic-core==2.50.1 \
    && sed -i '/^import IPython.display$/d' "$root/deps/mediapy/__init__.py"

# The OpenPose scorer uses the VBench CPU build of Detectron2 with the COCO keypoint configs.
RUN root=/opt/adapters/coco-openpose \
    && mkdir -p "$root" \
    && cp -r /opt/vbench/detectron2 "$root/" \
    && curl -fsSL --http1.1 --retry 4 --retry-all-errors https://codeload.github.com/facebookresearch/detectron2/tar.gz/v0.6 -o /tmp/detectron.tgz \
    && echo '9757fed05fa32acc2116ea038185f08409d5e854573e70f41909a358b70d1004  /tmp/detectron.tgz' | sha256sum -c - \
    && tar -xzf /tmp/detectron.tgz --strip-components=1 -C "$root/detectron2/model_zoo" \
        detectron2-0.6/configs/Base-RCNN-FPN.yaml \
        detectron2-0.6/configs/COCO-Keypoints/Base-Keypoint-RCNN-FPN.yaml \
        detectron2-0.6/configs/COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml \
    && rm /tmp/detectron.tgz

ARG SAMA_REVISION=85441d5d42e6335f66282b92016eae7266df436e
COPY sama-inference.patch ascend910b/sama.patch /tmp/
RUN root=/opt/adapters/sama \
    && source="SAMA-$SAMA_REVISION" \
    && mkdir -p "$root" \
    && curl --http1.1 -fsSL --retry 3 "https://codeload.github.com/Cynthiazxy123/SAMA/tar.gz/$SAMA_REVISION" -o /tmp/sama.tgz \
    && echo '6ce82e157dc63303444aac30456227f44625e59aa580e7b7970e3c168dfecbd3  /tmp/sama.tgz' | sha256sum -c - \
    && tar -xzf /tmp/sama.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/diffsynth" \
        "$source/infer_sh/inference.py" "$source/examples/wanvideo/model_training/custom_utils.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sama-inference.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sama.patch \
    && ln -s /opt/klein/transformers /opt/klein/transformers-4.56.0.dist-info \
        /opt/wan/timm /opt/wan/cv2 /opt/wan/imageio /opt/wan/imageio-2.38.0.dist-info "$root/" \
    && rm /tmp/sama.tgz /tmp/sama-inference.patch /tmp/sama.patch

COPY video-sources.env ascend910b/fastwan-full.patch /tmp/
RUN . /tmp/video-sources.env \
    && root=/opt/adapters/fastwan-full \
    && mkdir -p "$root" \
    && curl --http1.1 -fsSL --retry 5 --retry-all-errors "https://codeload.github.com/hao-ai-lab/FastVideo/tar.gz/$FASTWAN_FULL_REVISION" -o /tmp/fastwan.tgz \
    && echo 'aeb476af54c4c42fa2ed7d44988fca2c9fb1b5a9e60104ebc17889b3de07d94c  /tmp/fastwan.tgz' | sha256sum -c - \
    && tar -xzf /tmp/fastwan.tgz --strip-components=1 -C "$root" \
        --exclude='*/fastvideo/tests' --exclude='*/fastvideo/benchmarks' \
        --exclude='*/fastvideo/train' --exclude='*/fastvideo/training' \
        --wildcards --no-wildcards-match-slash '*/fastvideo' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/fastwan-full.patch \
    && deps=/opt/tianyi/cosmos-h-surgical/deps \
    && ln -s "$deps/tqdm" "$deps/tqdm-4.70.1.dist-info" "$deps/pydantic" "$deps/pydantic-2.14.1.dist-info" \
        "$deps/pydantic_core" "$deps/pydantic_core-2.50.1.dist-info" "$root/" \
    && rm /tmp/fastwan.tgz /tmp/video-sources.env /tmp/fastwan-full.patch

RUN --mount=type=bind,source=model-sources.env,target=/tmp/model-sources.env \
    --mount=type=bind,source=ideogram4-checkpoints.patch,target=/tmp/ideogram4-checkpoints.patch \
    --mount=type=bind,source=ascend910b/ideogram4-fp8.patch,target=/tmp/ideogram4-fp8.patch \
    . /tmp/model-sources.env \
    && root=/opt/adapters/ideogram4 && mkdir -p "$root" \
    && src="ideogram4-$IDEOGRAM4_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ideogram-oss/ideogram4/tar.gz/$IDEOGRAM4_REVISION" -o /tmp/ideogram4.tgz \
    && echo 'c2be5a5b5218e0863d5776f1dfce70c96942a3ccca676bde97d729e7e0ddaad7  /tmp/ideogram4.tgz' | sha256sum -c - \
    && tar xzf /tmp/ideogram4.tgz -C "$root" --strip-components=1 "$src/src" "$src/LICENSE.md" "$src/model_licenses" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/ideogram4-checkpoints.patch \
    && patch --fuzz=0 -l -p1 -d "$root" < /tmp/ideogram4-fp8.patch \
    && rm /tmp/ideogram4.tgz

RUN --mount=type=bind,source=video-sources.env,target=/tmp/video-sources.env \
    --mount=type=bind,source=ascend910b/wan21-vace.patch,target=/tmp/wan21-vace.patch \
    . /tmp/video-sources.env \
    && root=/opt/adapters/wan21-vace \
    && mkdir -p "$root" \
    && cp -a /opt/tianyi/vace-preview/wan "$root/" \
    && curl -fsSL --retry 3 "https://raw.githubusercontent.com/Wan-Video/Wan2.1/$WAN21_REVISION/generate.py" -o "$root/generate.py" \
    && echo "0b12bde63bb316a91ad1462a3db073db4388ec96c818f7548f4e6487939427a4  $root/generate.py" | sha256sum -c - \
    && sed -i '/^class WanVaceMP/,$d' "$root/wan/vace.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/wan21-vace.patch

ARG SHOW_1_REVISION=35a71b6b107d7b73b730d26eeaacf64aa0e58d39
RUN root=/opt/adapters/show-1 \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/showlab/Show-1/tar.gz/$SHOW_1_REVISION" -o /tmp/show-1.tgz \
    && echo "8a2a767a6cb1a68319fb7b04953b8e5f3f1ee4f4fc8ca59e0a3783628d2c5e8c  /tmp/show-1.tgz" | sha256sum -c - \
    && tar -xzf /tmp/show-1.tgz --strip-components=1 -C "$root" --wildcards '*/showone' '*/LICENSE' \
    && rm /tmp/show-1.tgz

RUN root=/opt/adapters/pidinet \
    && mkdir -p "$root/tianyi_pidinet" \
    && printf '%s\n' 'controlnet-aux==0.0.9 --hash=sha256:c0401e0f1992562889f15865ede34c0e9b7fbc432aed2d19f7de461a524cc9d8' > /tmp/pidinet.txt \
    && python -m pip install --no-cache-dir --no-compile --no-deps --require-hashes --target /tmp/pidinet -r /tmp/pidinet.txt \
    && cp -r /tmp/pidinet/controlnet_aux/pidi /tmp/pidinet/controlnet_aux/util.py "$root/tianyi_pidinet/" \
    && cp /tmp/pidinet/controlnet_aux-0.0.9.dist-info/LICENSE.txt "$root/" \
    && sed -i 's/torch.load(model_path)/torch.load(model_path, map_location="cpu", weights_only=True)/' "$root/tianyi_pidinet/pidi/__init__.py" \
    && rm -rf /tmp/pidinet /tmp/pidinet.txt

ARG FLEXIACT_REVISION=de9fe1d536732c4d1a384577b5ae54f8fc1730d7
RUN --mount=type=bind,source=ascend910b/flexiact.patch,target=/tmp/flexiact.patch \
    root=/opt/adapters/flexiact \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/shiyi-zh0408/FlexiAct/tar.gz/$FLEXIACT_REVISION" -o /tmp/flexiact.tgz \
    && echo '28d58fb3b7f1a3eda3cec99d5cb0ac084fe0ec901bc6d817760127badccf7ea8  /tmp/flexiact.tgz' | sha256sum -c - \
    && tar -xzf /tmp/flexiact.tgz --strip-components=1 -C "$root" --wildcards --no-wildcards-match-slash \
        '*/LICENSE' '*/models/FlexiAct_processor.py' '*/models/attention_processor.py' \
        '*/models/autoencoder_kl_cogvideox.py' '*/models/my_CogVideoI2V.py' '*/models/my_pipeline_i2v.py' '*/scripts/utils.py' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/flexiact.patch \
    && rm /tmp/flexiact.tgz

# Z-Image uses a later Nunchaku revision. The packer and CUDA op wrappers are unchanged.
RUN --mount=type=bind,source=model-sources.env,target=/tmp/model-sources.env \
    . /tmp/model-sources.env \
    && root=/opt/adapters/nunchaku-z && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/nunchaku-tech/nunchaku/tar.gz/$NUNCHAKU_Z_REV" -o /tmp/nunchaku-z.tgz \
    && echo 'a1b36bb65d35133e8cf401a47c15e4be766b22befa4f32dd8dada2413a4dc14a  /tmp/nunchaku-z.tgz' | sha256sum -c - \
    && tar -xzf /tmp/nunchaku-z.tgz -C "$root" --strip-components=1 --wildcards --no-wildcards-match-slash \
        '*/LICENCE.txt' '*/nunchaku/utils.py' '*/nunchaku/ops/fused.py' '*/nunchaku/models/linear.py' \
        '*/nunchaku/models/attention_processors/zimage.py' '*/nunchaku/models/unets/unet_sdxl.py' \
        '*/nunchaku/models/transformers/transformer_zimage.py' '*/nunchaku/models/transformers/utils.py' \
    && rm /tmp/nunchaku-z.tgz

ARG WAN_MOVE_REVISION=80c58a7d2ad175fa82a4d57f79f2a1415317dcfa
RUN --mount=type=bind,source=ascend910b/wan-move.patch,target=/tmp/wan-move.patch \
    root=/opt/adapters/wan-move && source="Wan-Move-$WAN_MOVE_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ali-vilab/Wan-Move/tar.gz/$WAN_MOVE_REVISION" -o /tmp/wan-move.tgz \
    && echo '42887fac2edad39e28a5fe1819cd50ca0a75ff17aff4b318fe10fcbbd03047bb  /tmp/wan-move.tgz' | sha256sum -c - \
    && tar -xzf /tmp/wan-move.tgz -C "$root" --strip-components=1 --exclude='*/__pycache__' "$source/wan" "$source/LICENSE.txt" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/wan-move.patch \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/wan-move.tgz

FROM ascend_env AS ascend_base
COPY --from=ascend_geometry / /

COPY deci-v1.env /tmp/
RUN . /tmp/deci-v1.env && root=/opt/tianyi/deci-v1 \
    && release="https://huggingface.co/Deci/DeciDiffusion-v1-0/resolve/$DECI_V1_REVISION" \
    && mkdir -p "$root" && cd "$root" \
    && curl -fsSL "$release/pipeline.py" -o deci_v1.py \
    && echo "827c6d289d444c3f04cac9b7800c914ce69de61ac0a4c82dd32d7b807a305037  deci_v1.py" | sha256sum -c - \
    && sed -i '1i# Modified by Tianyi: update the Transformer2DModelOutput import for Diffusers 0.36.' deci_v1.py \
    && sed -i 's/from diffusers.models.transformer_2d import/from diffusers.models.transformers.transformer_2d import/' deci_v1.py \
    && curl -fsSL "$release/LICENSE-MODEL.md" -o LICENSE-MODEL.md \
    && cp /usr/share/common-licenses/Apache-2.0 LICENSE

# Expose the Philox extension without putting IMM's NumPy 1.26 on the import path.
RUN ln -s /opt/tianyi/imm/_imm_normal.so /usr/local/lib/python3.10/site-packages/

COPY --from=trellis_cann /opt/tianyi/trellis-cpp /opt/tianyi/trellis-cpp

COPY lumina-next.env ascend910b/lumina-next.patch /tmp/
RUN . /tmp/lumina-next.env && root=/opt/tianyi/lumina-next \
    && source="Lumina-T2X-$LUMINA_NEXT_REVISION" && package="$source/lumina_next_t2i" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Alpha-VLLM/Lumina-T2X/tar.gz/$LUMINA_NEXT_REVISION" -o /tmp/lumina.tgz \
    && echo '9866c5d692c2ef0cff99ab7682373480b978b3a527b2ce5901049de983722508  /tmp/lumina.tgz' | sha256sum -c - \
    && tar xzf /tmp/lumina.tgz -C "$root" --strip-components=1 "$source/LICENSE" \
        "$package/models" "$package/transport" "$package/configs/infer/settings.yaml" "$package/utils/cli.py" \
    && touch "$root/lumina_next_t2i/utils/__init__.py" \
    && patch --fuzz=0 -d "$root/lumina_next_t2i" -p1 < /tmp/lumina-next.patch \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/tianyi/lightningdit/torchdiffeq "$root/" \
    && rm /tmp/lumina.tgz

COPY model-sources.env ascend910b/flashvsr.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/flashvsr && source="FlashVSR-$FLASHVSR_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/OpenImagingLab/FlashVSR/tar.gz/$FLASHVSR_REVISION" -o /tmp/flashvsr.tgz \
    && echo '4e1f61268a70f7613f68f91ffc26b5d16eb2f009610b0d283ec322e42376ff29  /tmp/flashvsr.tgz' | sha256sum -c - \
    && tar xzf /tmp/flashvsr.tgz -C "$root" --strip-components=1 "$source/LICENSE" \
        "$source/examples/WanVSR/utils" "$source/examples/WanVSR/prompt_tensor/posi_prompt.pth" \
        "$source/examples/WanVSR/infer_flashvsr_tiny.py" "$source/diffsynth/models/utils.py" \
        "$source/diffsynth/models/wan_video_dit.py" "$source/diffsynth/pipelines/base.py" \
        "$source/diffsynth/pipelines/flashvsr_tiny.py" "$source/diffsynth/schedulers/flow_match.py" \
    && touch "$root/diffsynth/__init__.py" "$root/examples/WanVSR/utils/__init__.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/flashvsr.patch \
    && ln -s /opt/wan/cv2 /opt/wan/imageio /opt/wan/imageio-*.dist-info "$root/" \
    && rm /tmp/flashvsr.tgz

COPY model-sources.env ascend910b/spectral-forcing.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/spectral-forcing && source="Spectral_Forcing-$SPECTRAL_FORCING_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/WeichenFan/Spectral_Forcing/tar.gz/$SPECTRAL_FORCING_REVISION" -o /tmp/spectral-forcing.tgz \
    && echo '440d7ad87babe1800cab02e43450c625f0122933b7e941feff79e0c8137284b8  /tmp/spectral-forcing.tgz' | sha256sum -c - \
    && tar -xzf /tmp/spectral-forcing.tgz -C "$root" --strip-components=1 \
        "$source/denoiser.py" "$source/model_jit.py" "$source/util/model_util.py" "$source/LICENSE" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/spectral-forcing.patch \
    && rm /tmp/spectral-forcing.tgz

RUN mkdir /opt/sana-video \
    && ln -s /opt/klein039/diffusers* /opt/peft017/peft* /opt/wan/imageio /opt/wan/imageio-*.dist-info \
        /opt/tianyi/spatialedit/tokenizers* /opt/tianyi/spatialedit/huggingface_hub* /opt/sana-video/

ARG SANA_WM_REVISION=f9178744c096dcf2a2ea773da183e341bcbeb044
COPY sana-wm-a100.patch ascend910b/sana-wm.patch ascend910b/sana-wm-diffusers.patch /tmp/
RUN root=/opt/tianyi/sana-wm && source="Sana-$SANA_WM_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVlabs/Sana/tar.gz/$SANA_WM_REVISION" -o /tmp/sana-wm.tgz \
    && echo '9b148c6b8bb15cdf3bde347cda4986cdd3decd5a0fd3a282fda0cd6f029c86f2  /tmp/sana-wm.tgz' | sha256sum -c - \
    && tar -xzf /tmp/sana-wm.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/diffusion" "$source/sana/tools" "$source/tools/download.py" \
        "$source/inference_video_scripts/wm" "$source/asset/sana_wm/demo_0_pose.npy" "$source/asset/sana_wm/demo_0_intrinsics.npy" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sana-wm-a100.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sana-wm.patch \
    && sed -i -E 's/torch\.cuda\.(empty_cache|is_available|synchronize)\(\)/torch.npu.\1()/g' \
        "$root/inference_video_scripts/wm/inference_sana_wm.py" "$root/diffusion/refiner/diffusers_ltx2_refiner.py" \
    && echo 'from .sana_multi_scale_video_camctrl import SanaMSVideoCamCtrl, SanaMSVideoCamCtrl_1600M_P1_D20' > "$root/diffusion/model/nets/__init__.py" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        diffusers==0.38.0 termcolor==3.1.0 addict==2.4.0 platformdirs==4.11.11 importlib-metadata==9.0.1 zipp==3.23.1 \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sana-wm-diffusers.patch \
    && ln -s /opt/tianyi/sana/mmcv /opt/tianyi/sana/pyrallis* /opt/tianyi/sana/typing_inspect* /opt/tianyi/sana/mypy_extensions* \
        /opt/tianyi/sana/yapf* /opt/tianyi/sana/tomli* /opt/tianyi/sana/pytz* /opt/tianyi/flashdreams/triton* \
        /opt/wan/timm* /opt/wan/cv2 /opt/wan/imageio /opt/wan/imageio-*.dist-info /opt/sana-video/tokenizers* \
        /opt/sana-video/huggingface_hub* /opt/pixart/ftfy* /opt/pixart/wcwidth* "$root/" \
    && rm /tmp/sana-wm.tgz /tmp/sana-wm*.patch

COPY video-sources.env /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/hotshot \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        diffusers==0.22.0 transformers==4.29.1 accelerate==0.18.0 huggingface-hub==0.25.2 tokenizers==0.13.3 \
    && curl -fsSL --retry 3 "https://codeload.github.com/hotshotco/Hotshot-XL/tar.gz/$HOTSHOT_REVISION" -o /tmp/hotshot.tgz \
    && echo 'ecae5a41bff9f092003007475fe218261978391299ab6e0adb1de263e961e1c4  /tmp/hotshot.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hotshot.tgz --strip-components=1 -C "$root" --wildcards '*/hotshot_xl' '*/LICENSE' \
    && rm /tmp/hotshot.tgz /tmp/video-sources.env \
    && ln -s /opt/wan/imageio /opt/wan/imageio-*.dist-info "$root/"

COPY ascend910b/sana-video-native.patch /tmp/
RUN root=/opt/tianyi/sana-video-native && wm=/opt/tianyi/sana-wm && source="Sana-$SANA_WM_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVlabs/Sana/tar.gz/$SANA_WM_REVISION" -o /tmp/sana-video.tgz \
    && echo '9b148c6b8bb15cdf3bde347cda4986cdd3decd5a0fd3a282fda0cd6f029c86f2  /tmp/sana-video.tgz' | sha256sum -c - \
    && tar -xzf /tmp/sana-video.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/diffusion" "$source/sana/tools" "$source/tools/download.py" \
        "$source/inference_video_scripts/inference_sana_video.py" \
        "$source/configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/sana-video-native.patch \
    && echo 'from diffusion.scheduler.dpm_solver import DPMS' > "$root/diffusion/__init__.py" \
    && echo 'from .sana_multi_scale_video import SanaMSVideo_2000M_P2_D20' > "$root/diffusion/model/nets/__init__.py" \
    && truncate -s 0 "$root/diffusion/data/datasets/__init__.py" "$root/diffusion/model/wan/__init__.py" \
    && ln -s /opt/klein037/diffusers* /opt/kleinkv/transformers* /opt/kleinkv/peft* /opt/kleinkv/tokenizers* \
        "$wm"/termcolor* "$wm"/addict* "$wm"/platformdirs* "$wm"/importlib_metadata* "$wm"/zipp* \
        /opt/wan/timm* /opt/wan/imageio /opt/wan/imageio-*.dist-info /opt/wan/cv2 "$root/" \
    && rm /tmp/sana-video.tgz /tmp/sana-video-native.patch

COPY model-sources.env ascend910b/pixeldit.patch /tmp/
RUN . /tmp/model-sources.env && root=/opt/tianyi/pixeldit && source="PixelDiT-$PIXELDIT_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVlabs/PixelDiT/tar.gz/$PIXELDIT_REVISION" -o /tmp/pixeldit.tgz \
    && echo '8093a7538ea00c125c3d6653b561e63505c261d12598905c41810a02e0853b53  /tmp/pixeldit.tgz' | sha256sum -c - \
    && tar -xzf /tmp/pixeldit.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$source/README.md" "$source/c2i/configs/pix256_xl.yaml" "$source/c2i/src/diffusion.py" \
        "$source/pixdit_core/__init__.py" "$source/pixdit_core/modules.py" "$source/pixdit_core/pixeldit_c2i.py" \
        "$source/pixdit_core/pixeldit_t2i.py" "$source/t2i/inference.py" "$source/t2i/diffusion" \
        "$source/t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml" \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/tianyi/sana/pyrallis* /opt/tianyi/sana/typing_inspect* \
        /opt/tianyi/sana/mypy_extensions* /opt/tianyi/sana/termcolor* /opt/tianyi/sana/pytz* "$root/t2i/" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/pixeldit.patch \
    && ln -s /opt/wan/timm "$root/" \
    && rm /tmp/pixeldit.tgz /tmp/pixeldit.patch /tmp/model-sources.env

COPY model-sources.env trellis2-inference.patch ascend910b/trellis2.patch /tmp/
COPY trellis2-muxic500/boundary_faces.py /opt/tianyi/trellis2/
RUN set -eu; . /tmp/model-sources.env; root=/opt/tianyi/trellis2; source="TRELLIS.2-$TRELLIS2_REVISION"; \
    curl -fsSL --retry 3 "https://codeload.github.com/microsoft/TRELLIS.2/tar.gz/$TRELLIS2_REVISION" -o /tmp/trellis2.tgz \
    && echo '65729b2e0d6a96b429379e4cf04c67be38880fcca57e4673e94f300854e75389  /tmp/trellis2.tgz' | sha256sum -c - \
    && tar -xzf /tmp/trellis2.tgz --strip-components=1 -C "$root" "$source/LICENSE" "$source/trellis2" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/trellis2-inference.patch \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/trellis2.patch \
    && ln -s /opt/tianyi/pixal3d/pixal3d/modules/sparse/conv/conv_puretorch.py "$root/trellis2/modules/sparse/conv/" \
    && ln -s /opt/insightface/easydict "$root/" \
    && rm /tmp/trellis2.tgz /tmp/trellis2*.patch /tmp/model-sources.env

COPY ascend910b/build-pusa.sh ascend910b/pusa.patch /tmp/pusa/
RUN cd /tmp/pusa && bash build-pusa.sh && cd / && rm -r /tmp/pusa

# Pi3 and the VGGT camera utilities used by CO3D-10.
COPY model-sources.env ascend910b/pi3.patch /tmp/
ARG PI3_REVISION=9fa3ddb3f8d53041f8b2738df404f62223bbaa7b
RUN set -eu; root=/opt/tianyi/pi3; source="Pi3-$PI3_REVISION"; \
    mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/yyfz/Pi3/tar.gz/$PI3_REVISION" -o /tmp/pi3.tgz \
    && echo '017c226430e69bd3508940f326bce3db6e3eb778d7efe088b7fe6374cd550431  /tmp/pi3.tgz' | sha256sum -c - \
    && tar -xzf /tmp/pi3.tgz --strip-components=1 -C "$root" "$source/LICENSE" "$source/pi3" \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/pi3.patch \
    && rm /tmp/pi3.tgz /tmp/pi3.patch
RUN set -eu; . /tmp/model-sources.env; root=/opt/tianyi/vggt; source="vggt-$VGGT_REVISION"; \
    mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/facebookresearch/vggt/tar.gz/$VGGT_REVISION" -o /tmp/vggt.tgz \
    && echo 'df4e7de1184bcb28ad6b4a83ead828f34ba42fb18be03c034801ffeb3a058f91  /tmp/vggt.tgz' | sha256sum -c - \
    && tar -xzf /tmp/vggt.tgz --strip-components=1 -C "$root" "$source/LICENSE.txt" \
        "$source/vggt/utils/geometry.py" "$source/vggt/utils/rotation.py" "$source/vggt/dependency/distortion.py" \
    && rm /tmp/vggt.tgz /tmp/model-sources.env

ARG VIDXTEND_REVISION=76b7dc6622855536baa1d9b049f63aa1b44e53d9
COPY ascend910b/vidxtend.patch /tmp/
RUN root=/opt/tianyi/vidxtend && source="vidxtend-$VIDXTEND_REVISION" && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/painebenjamin/vidxtend/tar.gz/$VIDXTEND_REVISION" -o /tmp/vidxtend.tgz \
    && echo '0d2369965d433ff167643c9a90da4b50c0136b8eb6f041f7b5461d29a7dcb046  /tmp/vidxtend.tgz' | sha256sum -c - \
    && tar -xzf /tmp/vidxtend.tgz --strip-components=1 -C "$root" "$source/LICENSE" "$source/src" \
    && patch -l -p1 --fuzz=0 -d "$root/src/vidxtend" < /tmp/vidxtend.patch \
    && ln -s /opt/wan/timm /opt/comfy/kornia /opt/comfy/kornia_rs /opt/pixart/ftfy /opt/pixart/wcwidth "$root/src/" \
    && rm /tmp/vidxtend.tgz /tmp/vidxtend.patch

ARG NV_GENERATE_REVISION=da438fec6484cdb6f421f8c7051d954ebefff730
ARG RADIMAGENET_REVISION=0639bcaa1d7ac6a92a2ba1629603cb58da61d6c5
COPY nv-generate-ixi-fid.patch ascend910b/nv-generate.patch /tmp/
RUN root=/opt/tianyi/nv-generate && source="NV-Generate-CTMR-$NV_GENERATE_REVISION" && rad="radimagenet-models-$RADIMAGENET_REVISION" \
    && mkdir -p "$root/radimagenet" \
    && curl -fsSL --retry 3 "https://codeload.github.com/NVIDIA-Medtech/NV-Generate-CTMR/tar.gz/$NV_GENERATE_REVISION" -o /tmp/maisi.tgz \
    && echo '085b2a4649e314fd51edb608d9dd02435b1ecd4b0137ef9f79c04b4cd06fd8a2  /tmp/maisi.tgz' | sha256sum -c - \
    && tar -xzf /tmp/maisi.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/configs" "$source/scripts" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Warvito/radimagenet-models/tar.gz/$RADIMAGENET_REVISION" -o /tmp/rad.tgz \
    && echo '1ed9139ba13e0fe44f0466626985e721cc9894d7b5c774e171da6e1c98440703  /tmp/rad.tgz' | sha256sum -c - \
    && tar -xzf /tmp/rad.tgz -C "$root/radimagenet" --strip-components=1 "$rad/LICENSE" "$rad/radimagenet_models" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/nv-generate-ixi-fid.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/nv-generate.patch \
    && ln -s /opt/tianyi/zipmo/fire /opt/tianyi/zipmo/termcolor /opt/tianyi/wavedit/deps/nibabel "$root/" \
    && cp -r /opt/tianyi/wavedit/deps/monai "$root/" \
    && sed -i 's/torch\.cuda/torch.npu/g;s/"cuda"/"npu"/g' "$root"/monai/apps/generation/maisi/networks/autoencoderkl_maisi.py \
        "$root"/monai/apps/generation/maisi/networks/diffusion_model_unet_maisi.py \
    && rm /tmp/maisi.tgz /tmp/rad.tgz /tmp/nv-generate-ixi-fid.patch /tmp/nv-generate.patch

ARG GAME_EDITING_REVISION=38351f63180a6f89bd51918859aa8a4d7580347f
COPY ascend910b/diffsynth-wan.patch ascend910b/game-editing.patch /tmp/
RUN root=/opt/tianyi/game-editing && source="AlayaRenderer-$GAME_EDITING_REVISION/game_editing" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/AlayaLab/AlayaRenderer/tar.gz/$GAME_EDITING_REVISION" -o /tmp/game-editing.tgz \
    && echo '56de51a727d3003f246f1cc6c0ed74e81a7b47417735863715c738a73b5b818b  /tmp/game-editing.tgz' | sha256sum -c - \
    && tar -xzf /tmp/game-editing.tgz -C "$root" --strip-components=2 \
        "$source/LICENSE" "$source/diffsynth" "$source/examples/wanvideo/model_inference" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/diffsynth-wan.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/game-editing.patch \
    && ln -s /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/game-editing.tgz /tmp/game-editing.patch /tmp/diffsynth-wan.patch

ARG VISTA4D_REVISION=0aebdee6384af74868c1ce392719bbe619a405ef
COPY vista4d-offload.patch ascend910b/diffsynth-wan.patch ascend910b/vista4d.patch /tmp/
RUN root=/opt/tianyi/vista4d && source="Vista4D-$VISTA4D_REVISION" \
    && mkdir -p "$root/deps" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Eyeline-Labs/Vista4D/tar.gz/$VISTA4D_REVISION" -o /tmp/vista4d.tgz \
    && echo 'e8380abc8a789ab9ffadc22cd3c0ab9acac19e7f67ebb5ae920982953ba0a7fc  /tmp/vista4d.tgz' | sha256sum -c - \
    && tar -xzf /tmp/vista4d.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/diffsynth" "$source/scripts" "$source/utils" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/vista4d-offload.patch \
    && patch -l --no-backup-if-mismatch --fuzz=0 -p1 -d "$root" < /tmp/diffsynth-wan.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/vista4d.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" openexr==3.3.3 natsort==8.4.0 \
    && ln -s /opt/wan/cv2 /opt/wan/imageio /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth \
        /opt/tianyi/spatialedit/tokenizers* /opt/tianyi/spatialedit/huggingface_hub* "$root/deps/" \
    && rm /tmp/vista4d.tgz /tmp/vista4d-offload.patch /tmp/diffsynth-wan.patch /tmp/vista4d.patch

ARG STABLE_AVATAR_REVISION=38625187dc10913ba4facc32341a841ce0a8f29b
COPY ascend910b/stable-avatar.patch /tmp/
RUN root=/opt/tianyi/stable-avatar && source="StableAvatar-$STABLE_AVATAR_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Francis-Rings/StableAvatar/tar.gz/$STABLE_AVATAR_REVISION" -o /tmp/stable-avatar.tgz \
    && echo 'b3cc4029156806abe156077acee16525be46ab77ff3ee01cc0d8a07ae265e02e  /tmp/stable-avatar.tgz' | sha256sum -c - \
    && tar -xzf /tmp/stable-avatar.tgz -C "$root" --strip-components=1 "$source/LICENSE.txt" "$source/wan" "$source/deepspeed_config" \
    && sed -i 's/\r$//' "$root/wan/models/wan_fantasy_transformer3d_1B.py" "$root/wan/pipeline/wan_inference_long_pipeline.py" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/stable-avatar.patch \
    && ln -s /opt/tianyi/qwen2vl-flux/deps/diffusers* /opt/tianyi/humo/librosa* /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/stable-avatar.tgz /tmp/stable-avatar.patch

ARG CONFLUX_SPACE_REVISION=f5efb35ab2a212c3806c45642a0d7c5cafb23e6e
COPY ascend910b/conflux.patch /tmp/
RUN root=/opt/tianyi/conflux \
    && source="https://huggingface.co/spaces/mxvp/conflux-chest-ct-demo/resolve/$CONFLUX_SPACE_REVISION" \
    && mkdir -p "$root/cflx" \
    && for file in README.md pipeline.py cflx/__init__.py cflx/vae.py cflx/dit.py cflx/flow.py; do \
        curl -fsSL --retry 3 "$source/$file" -o "$root/$file" || exit 1; \
    done \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/conflux.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/prep" SimpleITK==2.5.3 pydicom==3.0.2 \
    && rm /tmp/conflux.patch

ARG THINKSOUND_REVISION=4e2cfd57efaaf40c90460d8111b6a3c1e7dfb2f0
COPY thinksound-inference.patch ascend910b/thinksound.patch /tmp/
RUN root=/opt/tianyi/thinksound && source="ThinkSound-$THINKSOUND_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/QwenAudio/ThinkSound/tar.gz/$THINKSOUND_REVISION" -o /tmp/thinksound.tgz \
    && echo '6e40067b84041c28aeb72bb2086b0b4bec4a4e05ac2140851655936ff96be05d  /tmp/thinksound.tgz' | sha256sum -c - \
    && tar -xzf /tmp/thinksound.tgz -C "$root" --strip-components=1 "$source/README.md" "$source/third_party" \
        "$source/ThinkSound" "$source/data_utils" "$source/extract_latents.py" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/thinksound-inference.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/thinksound.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        alias-free-torch==0.0.6 descript-audio-codec==1.0.0 open-clip-torch==2.32.0 vector-quantize-pytorch==1.9.14 \
        rich==14.0.0 markdown-it-py==3.0.0 mdurl==0.1.2 pygments==2.19.2 \
    && ln -s /opt/tianyi/wavedit/deps/pandas* /opt/tianyi/wavedit/deps/tzdata* /opt/tianyi/wavedit/deps/pytz* \
        /opt/tianyi/wam/dateutil /opt/tianyi/wam/six.py /opt/flux/sentencepiece* \
        /opt/tianyi/nava/deps/torchaudio* /opt/wan/timm /opt/pixart/ftfy /opt/pixart/wcwidth "$root/deps/" \
    && rm "$root/deps/dac/__init__.py" "$root/deps/dac/nn/__init__.py" \
        /tmp/thinksound.tgz /tmp/thinksound-inference.patch /tmp/thinksound.patch

ARG LIVETALK_REVISION=e0d555fc5edf8516fbed2c955f1c0f4b32476abb
ARG LIVETALK_OMNIAVATAR_REVISION=1536bf31abaec74364fb7d5883470d5b23ffa7f8
COPY ascend910b/livetalk.patch /tmp/
RUN root=/opt/tianyi/livetalk && live=LiveTalk-$LIVETALK_REVISION && omni=OmniAvatar-$LIVETALK_OMNIAVATAR_REVISION \
    && mkdir -p "$root/OmniAvatar" \
    && curl -fsSL --retry 3 "https://codeload.github.com/GAIR-NLP/LiveTalk/tar.gz/$LIVETALK_REVISION" -o /tmp/livetalk.tgz \
    && echo '39c0784a78ad68ffbc7b192892ecfd067f391c8bb528313e847ab579cc57d30b  /tmp/livetalk.tgz' | sha256sum -c - \
    && curl -fsSL --retry 3 "https://codeload.github.com/Omni-Avatar/OmniAvatar/tar.gz/$LIVETALK_OMNIAVATAR_REVISION" -o /tmp/omni.tgz \
    && echo '1cc0174223aeb3ba3ef15a91cf46ce6425fed4bdf97307b439324aa9492981b3  /tmp/omni.tgz' | sha256sum -c - \
    && tar -xzf /tmp/livetalk.tgz -C "$root" --strip-components=1 "$live/configs" "$live/demo_utils" "$live/model" \
        "$live/pipeline" "$live/scripts" "$live/utils" "$live/wan" \
    && tar -xzf /tmp/omni.tgz -C "$root/OmniAvatar" --strip-components=1 "$omni/OmniAvatar" "$omni/scripts" \
    && (cd "$root" && bash -e scripts/add_patch.sh) \
    && sed -n '/^import torchvision.transforms as transforms/p; /^import torch.nn.functional as F/p; /^def match_size(/,/^    return image$/p' \
        "$root/OmniAvatar/scripts/inference.py" > "$root/resize.py" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/livetalk.patch \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/flux/sentencepiece* /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/livetalk.tgz /tmp/omni.tgz /tmp/livetalk.patch

COPY model-sources.env mapanything-local-dino.patch ascend910b/mapanything.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/mapanything && source="map-anything-$MAPANYTHING_REVISION" \
    && curl -fsSL "https://codeload.github.com/facebookresearch/map-anything/tar.gz/$MAPANYTHING_REVISION" -o /tmp/mapanything.tgz \
    && echo '22ad290bbbc8b48e5eb0612c0851f7b681a867f498a5dcf0f2fd3d4bf5713d3b  /tmp/mapanything.tgz' | sha256sum -c - \
    && tar xzf /tmp/mapanything.tgz --strip-components=1 -C "$root" "$source/mapanything" "$source/configs" "$source/LICENSE" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        uniception==0.1.7 hydra-core==1.3.8 omegaconf==2.3.1 jaxtyping==0.3.7 \
        wadler-lindig==0.1.8 natsort==8.4.0 orjson==3.13.0 python-box==7.4.1 \
    && ln -s /opt/wan/timm /opt/wan/cv2 "$root/deps/" \
    && patch --fuzz=0 -p1 -d "$root/deps" < /tmp/mapanything-local-dino.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/mapanything.patch \
    && rm /tmp/mapanything.tgz /tmp/mapanything*.patch /tmp/model-sources.env

ARG HUMMINGBIRD_REVISION=cef62066c1d4ddc7475518d5d10a5abb48ddefc2
RUN root=/opt/tianyi/hummingbird && mkdir -p "$root" \
    && source="Hummingbird-$HUMMINGBIRD_REVISION" && turbo="$source/t2v/acceleration/t2v-turbo" \
    && curl -fsSL --retry 3 "https://codeload.github.com/AMD-AGI/Hummingbird/tar.gz/$HUMMINGBIRD_REVISION" -o /tmp/hummingbird.tgz \
    && echo 'ea5511f9539cc6f81dbb146266e715bea6bf1bb0f5de520b8358ba744aafc2bc  /tmp/hummingbird.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hummingbird.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/NOTICES" "$source/t2v/configs/inference_t2v_512_v2.0_distil_09B.yaml" \
        "$turbo/lvdm" "$turbo/pipeline" "$turbo/scheduler" "$turbo/utils" \
    && ln -s /opt/tianyi/ultrashape/pytorch_lightning* /opt/tianyi/ultrashape/lightning_fabric /opt/tianyi/arm-nss/lightning_utilities* \
        /opt/tianyi/diffree/torchmetrics* /opt/tianyi/stable-fast-3d/open_clip* /opt/comfy/kornia* \
        /opt/wan/timm /opt/wan/cv2 /opt/wan/imageio /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/hummingbird.tgz

ARG GAMECRAFT_REVISION=9a35ecf495a1b97b4929524fff442481069ecdc2
COPY gamecraft-requests.patch ascend910b/gamecraft.patch /tmp/
RUN root=/opt/tianyi/gamecraft && mkdir -p "$root/deps" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/Hunyuan-GameCraft-1.0/tar.gz/$GAMECRAFT_REVISION" -o /tmp/gamecraft.tgz \
    && echo '84c12eff9604333536766051cff73af181425f60a75c52a872ba0240e15ef833  /tmp/gamecraft.tgz' | sha256sum -c - \
    && tar -xzf /tmp/gamecraft.tgz -C "$root" --strip-components=1 --wildcards '*/hymm_sp' '*/LICENSE' '*/Notice.txt' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/gamecraft-requests.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/gamecraft.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" loguru==0.7.3 \
    && ln -s /opt/wan/imageio* /opt/wan/cv2 /opt/wan/timm /opt/tianyi/mapanything/deps/jaxtyping /opt/tianyi/mapanything/deps/wadler_lindig \
        /opt/vbench/matplotlib /opt/vbench/mpl_toolkits /opt/vbench/contourpy /opt/vbench/cycler /opt/vbench/fontTools \
        /opt/vbench/kiwisolver /opt/vbench/pyparsing /opt/vbench/dateutil /opt/vbench/six.py "$root/deps/" \
    && rm /tmp/gamecraft.tgz /tmp/gamecraft*.patch

ARG WBENCH_NAVIGATION_REVISION=22d92e689761ba8fbf41d43c60dac6fac4e6e25c
ARG MEGASAM_REVISION=a27b4e633c5cc0828a62ed943ef9f6505705fd3f
ARG MEGASAM_BASE_REVISION=ee9ac6af512c09ed48264c6933eeeb66d31a0dc9
COPY --from=wbench_corr /tmp/correlation.so /opt/tianyi/wbench/
COPY gamecraft-wbench.patch gamecraft-megasam.patch ascend910b/wbench.patch /tmp/
RUN root=/opt/tianyi/wbench && mega="$root/third_party/mega-sam" \
    && curl -fsSL --retry 3 "https://codeload.github.com/meituan-longcat/WBench/tar.gz/$WBENCH_NAVIGATION_REVISION" -o /tmp/wbench.tgz \
    && curl -fsSL --retry 3 "https://codeload.github.com/mega-sam/mega-sam/tar.gz/$MEGASAM_REVISION" -o /tmp/mega.tgz \
    && curl -fsSL --retry 3 "https://codeload.github.com/mega-sam/base/tar.gz/$MEGASAM_BASE_REVISION" -o /tmp/mega-base.tgz \
    && echo '78a897d3d3497847525a870038ee967aa5172baac84ab84d569529daa491f128  /tmp/wbench.tgz' | sha256sum -c - \
    && echo 'c3eb4925b96d707227cceefa6ce9a3e547a183bba71453dda535e36d10e61226  /tmp/mega.tgz' | sha256sum -c - \
    && echo 'e57ab7fd25aa2837165cb0d612955d3f75a0cb9e3e1c530eb0120f6f0031319f  /tmp/mega-base.tgz' | sha256sum -c - \
    && tar -xzf /tmp/wbench.tgz -C "$root" --strip-components=1 --wildcards '*/src' '*/tools/run_megasam.py' '*/LICENSE' \
    && mkdir -p "$mega/base" \
    && tar -xzf /tmp/mega.tgz -C "$mega" --strip-components=1 --wildcards '*/Depth-Anything' '*/UniDepth/unidepth' \
        '*/UniDepth/scripts/demo_mega-sam.py' '*/camera_tracking_scripts' '*/LICENSE' \
    && tar -xzf /tmp/mega-base.tgz -C "$mega/base" --strip-components=1 --wildcards '*/droid_slam' '*/LICENSE' \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/gamecraft-wbench.patch \
    && patch -l --fuzz=0 -p1 -d "$mega" < /tmp/gamecraft-megasam.patch \
    && patch -l --fuzz=0 -p1 -d "$mega" < /tmp/wbench.patch \
    && rm /tmp/wbench.tgz /tmp/mega*.tgz /tmp/gamecraft-*.patch /tmp/wbench.patch

COPY model-sources.env /tmp/model-sources.env
RUN set -e; . /tmp/model-sources.env; root=/opt/tianyi/slam3r; mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/PKU-VCL-3DV/SLAM3R/tar.gz/$SLAM3R_REVISION" -o /tmp/slam3r.tgz \
    && tar -xzf /tmp/slam3r.tgz --strip-components=1 -C "$root" --wildcards '*/slam3r' '*/LICENSE' \
    && rm /tmp/slam3r.tgz /tmp/model-sources.env

COPY model-sources.env /tmp/model-sources.env
RUN set -e; . /tmp/model-sources.env; root=/opt/tianyi/ldm3d-sr; mkdir -p "$root" \
    && url="https://raw.githubusercontent.com/huggingface/diffusers/$LDM3D_SR_PIPELINE_REVISION" \
    && pipeline=pipeline_stable_diffusion_upscale_ldm3d.py \
    && curl -fsSL --retry 3 "$url/examples/community/$pipeline" -o "$root/$pipeline" \
    && curl -fsSL --retry 3 "$url/LICENSE" -o "$root/LICENSE" \
    && rm /tmp/model-sources.env

ARG VIDEOCRAFTER2_REVISION=f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6
COPY ascend910b/videocrafter2.patch /tmp/
RUN root=/opt/tianyi/videocrafter2 \
    && mkdir -p "$root" \
    && source="VideoCrafter-$VIDEOCRAFTER2_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/AILab-CVC/VideoCrafter/tar.gz/$VIDEOCRAFTER2_REVISION" -o /tmp/videocrafter2.tgz \
    && tar -xzf /tmp/videocrafter2.tgz -C "$root" --strip-components=1 \
        "$source/License" "$source/lvdm" "$source/utils" \
        "$source/configs/inference_t2v_512_v2.0.yaml" "$source/scripts/evaluation/funcs.py" \
    && sed -i 's/\r$//' "$root/scripts/evaluation/funcs.py" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/videocrafter2.patch \
    && rm /tmp/videocrafter2.tgz /tmp/videocrafter2.patch

ARG DREAMCUBE_REVISION=aa04a53c6542581b5b0a6faa575865d2d57b5243
COPY dreamcube-inference.patch /tmp/
RUN root=/opt/tianyi/dreamcube \
    && mkdir -p "$root" \
    && source="DreamCube-$DREAMCUBE_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Yukun-Huang/DreamCube/tar.gz/$DREAMCUBE_REVISION" -o /tmp/dreamcube.tgz \
    && tar -xzf /tmp/dreamcube.tgz -C "$root" --strip-components=1 \
        "$source/app.py" "$source/models" "$source/utils" "$source/external" "$source/README.md" \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/dreamcube-inference.patch \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* "$root/" \
    && rm /tmp/dreamcube.tgz /tmp/dreamcube-inference.patch

ARG PHYSX_ANYTHING_REVISION=e221826e6176d940905126d1894f9c1c933b70a8
COPY physx-anything-inference.patch ascend910b/physx-trellis.patch /tmp/
RUN root=/opt/tianyi/physx-anything \
    && mkdir -p "$root" \
    && source="PhysX-Anything-$PHYSX_ANYTHING_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ziangcao0312/PhysX-Anything/tar.gz/$PHYSX_ANYTHING_REVISION" -o /tmp/physx.tgz \
    && tar -xzf /tmp/physx.tgz -C "$root" --strip-components=1 "$source/trellis" "$source/dataset/overall_prompt.txt" "$source/LICENSE" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/physx-anything-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/physx-trellis.patch \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/insightface/easydict "$root/" \
    && rm /tmp/physx.tgz /tmp/physx-anything-inference.patch /tmp/physx-trellis.patch

ARG PHYSX_OMNI_REVISION=46fa1cd0b6883d4d14431d51c3326ef80a85ef64
COPY physx-omni-inference.patch ascend910b/physx-trellis.patch ascend910b/physx-omni.patch /tmp/
RUN root=/opt/tianyi/physx-omni \
    && mkdir -p "$root" \
    && source="PhysX-Omni-$PHYSX_OMNI_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ziangcao0312/PhysX-Omni/tar.gz/$PHYSX_OMNI_REVISION" -o /tmp/physx.tgz \
    && tar -xzf /tmp/physx.tgz -C "$root" --strip-components=1 "$source/trellis" "$source/dataset/example_64_finetune_rle.txt" "$source/1vlm_demo.py" "$source/LICENSE" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/physx-omni-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/physx-trellis.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/physx-omni.patch \
    && mv "$root/1vlm_demo.py" "$root/physx_omni_voxels.py" \
    && ln -s /opt/sd15/transformers* /opt/sd15/tokenizers* /opt/insightface/easydict "$root/" \
    && rm /tmp/physx.tgz /tmp/physx-omni-inference.patch /tmp/physx-trellis.patch /tmp/physx-omni.patch

ARG ZERO123_REVISION=f426883b1a7353d91ddc34a551dd91b6223e4ce8
ARG ZERO123_CLIP_REVISION=a1d071733d7111c9c014f024669f959182114e33
COPY model-sources.env zero123-inference.patch ascend910b/zero123.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/zero123 && mkdir -p "$root" \
    && source="zero123-$ZERO123_REVISION" && clip="CLIP-$ZERO123_CLIP_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/cvlab-columbia/zero123/tar.gz/$ZERO123_REVISION" -o /tmp/zero123.tgz \
    && tar -xzf /tmp/zero123.tgz -C "$root" --strip-components=2 "$source/zero123/ldm" "$source/zero123/configs" \
    && tar -xOzf /tmp/zero123.tgz "$source/LICENSE" > "$root/LICENSE" \
    && curl -fsSL --retry 3 "https://codeload.github.com/openai/CLIP/tar.gz/$ZERO123_CLIP_REVISION" -o /tmp/zero123-clip.tgz \
    && tar -xzf /tmp/zero123-clip.tgz -C "$root" --strip-components=1 "$clip/clip" \
    && tar -xOzf /tmp/zero123-clip.tgz "$clip/LICENSE" > "$root/clip/LICENSE" \
    && curl -fsSL --retry 3 "https://codeload.github.com/CompVis/taming-transformers/tar.gz/$DIFFREE_TAMING_REVISION" -o /tmp/taming.tgz \
    && tar -xzf /tmp/taming.tgz -C "$root" --strip-components=1 "taming-transformers-$DIFFREE_TAMING_REVISION/taming" \
    && tar -xOzf /tmp/taming.tgz "taming-transformers-$DIFFREE_TAMING_REVISION/License.txt" > "$root/taming/License.txt" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/zero123-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/zero123.patch \
    && ln -s /opt/tianyi/ultrashape/pytorch_lightning* /opt/tianyi/ultrashape/lightning_fabric /opt/tianyi/arm-nss/lightning_utilities* \
        /opt/tianyi/diffree/torchmetrics* /opt/comfy/kornia* /opt/pixart/ftfy /opt/pixart/wcwidth \
        /opt/audio/pooch /opt/audio/platformdirs /opt/wan/cv2 "$root/" \
    && rm /tmp/zero123.tgz /tmp/zero123-clip.tgz /tmp/taming.tgz /tmp/model-sources.env /tmp/zero123-inference.patch /tmp/zero123.patch

ARG HI3D_REVISION=aeb275b084c17c8f8ab30a4bc17e9ebc703fa83e
COPY hi3d-inference.patch ascend910b/hi3d.patch /tmp/
RUN root=/opt/tianyi/hi3d && mkdir -p "$root" \
    && source="Hi3D-Official-$HI3D_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/yanghb22-fdu/Hi3D-Official/tar.gz/$HI3D_REVISION" -o /tmp/hi3d.tgz \
    && tar -xzf /tmp/hi3d.tgz -C "$root" --strip-components=1 "$source/LICENSE" "$source/annotator" "$source/configs" \
        "$source/dataset" "$source/sgm" "$source/tools" "$source/vtdm" \
    && sed -i 's/\r$//' "$root/vtdm/encoders.py" "$root/vtdm/util.py" \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/hi3d-inference.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/hi3d.patch \
    && ln -s /opt/tianyi/zero123/clip /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        onnxruntime==1.20.1 opencv-python-headless==4.11.0.86 pillow==12.3.0 rembg==2.0.65 pymatting==1.1.14 \
        open-clip-torch==2.24.0 timm==0.6.12 webdataset==0.2.111 braceexpand==0.1.7 \
    && rm /tmp/hi3d.tgz /tmp/hi3d-inference.patch /tmp/hi3d.patch

ARG MOTIONPRO_REVISION=347097c0d1e76d299a089b00fcc247e927d9159a
COPY motionpro-inference.patch ascend910b/motionpro.patch /tmp/
RUN root=/opt/tianyi/motionpro && mkdir -p "$root" \
    && source="MotionPro-$MOTIONPRO_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/HiDream-ai/MotionPro/tar.gz/$MOTIONPRO_REVISION" -o /tmp/motionpro.tgz \
    && tar -xzf /tmp/motionpro.tgz -C "$root" --strip-components=1 \
        "$source/LICENSE" "$source/eval_mc_bench.py" "$source/sgm" "$source/vtdm" \
        "$source/tools/co-tracker/LICENSE.md" "$source/tools/co-tracker/cotracker" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/motionpro-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/motionpro.patch \
    && ln -s /opt/pixart/ftfy /opt/pixart/wcwidth /opt/wan/timm "$root/" \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        colorlog==6.12.0 open-clip-torch==3.3.0 kornia==0.7.3 kornia-rs==0.2.0 \
        pytorch-lightning==2.2.4 torchmetrics==1.4.3 lightning-utilities==0.11.8 \
    && rm /tmp/motionpro.tgz /tmp/motionpro-inference.patch /tmp/motionpro.patch

ARG OPENSORA_V2_REVISION=7ad6a96a135feb81f755c84fb391818718f6beb2
COPY opensora-v2-inference.patch ascend910b/opensora-v2.patch /tmp/
RUN root=/opt/tianyi/opensora-v2 && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/hpcaitech/Open-Sora/tar.gz/$OPENSORA_V2_REVISION" -o /tmp/opensora.tgz \
    && tar -xzf /tmp/opensora.tgz -C "$root" --strip-components=1 --wildcards \
        '*/opensora' '*/configs/diffusion/inference' '*/scripts/diffusion/inference.py' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/opensora-v2-inference.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/opensora-v2.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        accelerate==1.6.0 pandas==2.3.3 python-dateutil==2.9.0.post0 pytz==2025.2 tzdata==2025.2 \
        mmengine==0.10.7 addict==2.4.0 yapf==0.43.0 rich==14.0.0 markdown-it-py==3.0.0 mdurl==0.1.2 \
        termcolor==2.5.0 pygments==2.19.2 platformdirs==4.3.8 tomli==2.2.1 \
    && ln -s /opt/tianyi/wam/six.py /opt/comfy/sentencepiece* "$root/deps/" \
    && rm /tmp/opensora.tgz /tmp/opensora-v2-inference.patch /tmp/opensora-v2.patch

ARG HUNYUANIMAGE21_REVISION=307df8801d176740dafb67b2872c831cb9362cf9
COPY ascend910b/hunyuanimage21.patch /tmp/
RUN root=/opt/tianyi/hunyuanimage21 && mkdir -p "$root" \
    && source="HunyuanImage-2.1-$HUNYUANIMAGE21_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/HunyuanImage-2.1/tar.gz/$HUNYUANIMAGE21_REVISION" -o /tmp/hyimage.tgz \
    && tar -xzf /tmp/hyimage.tgz -C "$root" --strip-components=1 "$source/hyimage" "$source/LICENSE" "$source/NOTICE" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/hunyuanimage21.patch \
    && ln -s /opt/tianyi/vibe/loguru "$root/" \
    && rm /tmp/hyimage.tgz /tmp/hunyuanimage21.patch

COPY model-sources.env ascend910b/pyramid-flow.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/pyramid-flow && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/jy0205/Pyramid-Flow/tar.gz/$PYRAMID_FLOW_REVISION" -o /tmp/pyramid-flow.tgz \
    && tar -xzf /tmp/pyramid-flow.tgz -C "$root" --strip-components=1 --wildcards \
        '*/pyramid_dit' '*/video_vae' '*/trainer_misc' '*/diffusion_schedulers' '*/utils.py' '*/LICENSE' \
    && sed -i 's/"cuda"/"npu"/g; s/torch\.cuda\.empty_cache()/torch.npu.empty_cache()/g' "$root/pyramid_dit/pyramid_dit_for_video_gen_pipeline.py" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/pyramid-flow.patch \
    && ln -s /opt/flux/sentencepiece* "$root/" \
    && rm /tmp/pyramid-flow.tgz /tmp/pyramid-flow.patch /tmp/model-sources.env

ARG STABLE_ZERO123_REVISION=28d9d80d9d00f308244adfcf3be8b17ca0cb6465
ARG STABLE_ZERO123_MODEL_REVISION=cf432fdb51b0fdf05644d2408e898dc40b0fb21a
COPY ascend910b/stable-zero123.patch /tmp/
RUN root=/opt/tianyi/stable-zero123 \
    && source="threestudio-$STABLE_ZERO123_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/threestudio-project/threestudio/tar.gz/$STABLE_ZERO123_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/extern/ldm_zero123" \
            "$source/extern/__init__.py" "$source/load/zero123/sd-objaverse-finetune-c_concat-256.yaml" "$source/LICENSE" \
    && curl -fsSL --retry 3 "https://huggingface.co/stabilityai/stable-zero123/resolve/$STABLE_ZERO123_MODEL_REVISION/LICENSE_stable_zero123.md" -o "$root/LICENSE_MODEL.md" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/stable-zero123.patch && rm /tmp/stable-zero123.patch \
    && printf '%s\n' 'This Stability AI Model is licensed under the Stability AI Non-Commercial Research Community License, Copyright (c) Stability AI Ltd. All Rights Reserved.' > "$root/Notice"

RUN root=/opt/tianyi/nextstep \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        transformers==4.55.0 diffusers==0.34.0 accelerate==1.15.0 tabulate==0.9.0 \
    && ln -s /opt/wan/tokenizers* /opt/tianyi/vibe/loguru* "$root/"

RUN python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/terra \
        orbax-checkpoint==0.11.16 tensorstore==0.1.76 etils==1.12.2 simplejson==3.20.2 \
        nest-asyncio==1.6.0 humanize==4.12.3 importlib-resources==6.5.2 \
        rasterio==1.4.4 affine==2.4.0 cligj==0.7.2 click==8.2.1 click-plugins==1.1.1.2 attrs==25.3.0 pyparsing==3.2.3

COPY diffusers019-hub.patch /tmp/
RUN python -m pip install --no-deps --no-cache-dir --target /opt/tianyi/diffusers019 diffusers==0.19.3 \
    && patch -p1 --fuzz=0 -d /opt/tianyi/diffusers019 < /tmp/diffusers019-hub.patch \
    && rm /tmp/diffusers019-hub.patch

ARG STEREOPILOT_REVISION=ec87563542eafda33f667da3215e1f4d8b078f49
COPY ascend910b/stereopilot.patch /tmp/
RUN root=/opt/tianyi/stereopilot && mkdir -p "$root" \
    && source="StereoPilot-$STEREOPILOT_REVISION" \
    && curl -fsSL --retry 3 "https://codeload.github.com/KlingAIResearch/StereoPilot/tar.gz/$STEREOPILOT_REVISION" \
        | tar -xz -C "$root" --strip-components=1 "$source/models" "$source/utils" "$source/LICENSE" \
            "$source/submodules/Wan2_1/wan" "$source/submodules/Wan2_1/LICENSE.txt" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/stereopilot.patch && rm /tmp/stereopilot.patch
RUN ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth /opt/tianyi/stereopilot/

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/streamvggt && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/wzzheng/StreamVGGT/tar.gz/$STREAMVGGT_REVISION" -o /tmp/streamvggt.tgz \
    && echo '6fd696b5cb8ebb5a777a340d5fd8e853e8df543f76668b7015041ba8ff446482  /tmp/streamvggt.tgz' | sha256sum -c - \
    && tar -xzf /tmp/streamvggt.tgz --strip-components=1 -C "$root" --wildcards '*/src/streamvggt' '*/LICENSE.txt' \
    && sed -i 's/torch\.cuda\.amp\.autocast(enabled=False)/torch.autocast("npu", enabled=False)/g' "$root/src/streamvggt/models/streamvggt.py" \
    && rm /tmp/streamvggt.tgz /tmp/model-sources.env

COPY model-sources.env omnivggt-inference.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/omnivggt \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Livioni/OmniVGGT-official/tar.gz/$OMNIVGGT_REVISION" -o /tmp/omnivggt.tgz \
    && echo '13b6f6f2c1e26190b9636be6ffae17c89d8cbd25a1744ce9157c78ec8040428d  /tmp/omnivggt.tgz' | sha256sum -c - \
    && tar -xzf /tmp/omnivggt.tgz --strip-components=1 -C "$root" --wildcards '*/omnivggt' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/omnivggt-inference.patch \
    && sed -i "s/torch\.amp\.autocast('cuda', enabled=False)/torch.amp.autocast('npu', enabled=False)/g" "$root/omnivggt/models/omnivggt.py" \
    && rm /tmp/omnivggt.tgz /tmp/model-sources.env /tmp/omnivggt-inference.patch

# Load only the MMCM modules used by the text-to-video pipeline.
COPY --from=musev_source /opt/tianyi/musev /opt/tianyi/musev
COPY ascend910b/musev.patch /tmp/
RUN root=/opt/tianyi/musev \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/musev.patch \
    && cd "$root/MMCM/mmcm" \
    && truncate -s 0 __init__.py data/__init__.py data/emb/__init__.py utils/__init__.py \
        vision/__init__.py vision/data/__init__.py vision/feature_extractor/__init__.py \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        transformers==4.26.1 tokenizers==0.13.3 huggingface-hub==0.23.5 accelerate==0.25.0 peft==0.8.2 \
    && rm /tmp/musev.patch

COPY yume-5b-i2v.patch ascend910b/yume-5b.patch ascend910b/yume_sampler.py /tmp/
RUN root=/opt/tianyi/yume-5b \
    && mkdir -p "$root" \
    && curl -fsSL --retry 5 https://codeload.github.com/stdstu12/YUME/tar.gz/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b -o /tmp/yume.tgz \
    && echo '1d8fd12bc13de6fe70127d12151dadb087b387d32e18e27a4a78c4005ec23da0  /tmp/yume.tgz' | sha256sum -c - \
    && tar -xzf /tmp/yume.tgz --strip-components=1 -C "$root" --exclude=__pycache__ --exclude=.ipynb_checkpoints \
        --wildcards '*/LICENSE' '*/fastvideo/sample/sample_5b.py' '*/fastvideo/utils/fsdp_util.py' '*/wan23' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/yume-5b-i2v.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/yume-5b.patch \
    && truncate -s 0 "$root/wan23/modules/__init__.py" "$root/wan23/utils/__init__.py" \
    && python /tmp/yume_sampler.py "$root/fastvideo/sample/sample_5b.py" \
    && rm "$root/fastvideo/utils/fsdp_util.py" /tmp/yume.tgz /tmp/yume-5b-i2v.patch /tmp/yume-5b.patch /tmp/yume_sampler.py

COPY video-sources.env tuneavideo-diffusers018.patch ascend910b/tuneavideo.patch /tmp/
RUN . /tmp/video-sources.env \
    && root=/opt/tianyi/tuneavideo && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/showlab/Tune-A-Video/tar.gz/$TUNEAVIDEO_REVISION" -o /tmp/tuneavideo.tgz \
    && echo '3bc0702e3e2aa7fb5150377433baff603a9c93b027d813e30ee24639920643b0  /tmp/tuneavideo.tgz' | sha256sum -c - \
    && tar -xzf /tmp/tuneavideo.tgz --strip-components=1 -C "$root" --wildcards \
        '*/LICENSE' '*/tuneavideo/models' '*/tuneavideo/pipelines' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/tuneavideo-diffusers018.patch \
    && patch -l --fuzz=0 -p1 -d "$root" < /tmp/tuneavideo.patch \
    && python -m pip install --no-deps --no-cache-dir --target "$root" diffusers==0.18.2 \
    && sed -i 's/HfFolder, cached_download, hf_hub_download/HfFolder, hf_hub_download as cached_download, hf_hub_download/' \
        "$root/diffusers/utils/dynamic_modules_utils.py" \
    && rm /tmp/video-sources.env /tmp/tuneavideo.tgz /tmp/tuneavideo-diffusers018.patch /tmp/tuneavideo.patch

COPY joyai-echo-gguf.env /tmp/
ARG JOYAI_ECHO_MULTISHOT_REVISION=7968f3be590fd19b4748f05e0d3cf7b31ada89da
RUN . /tmp/joyai-echo-gguf.env \
    && root=/opt/tianyi/joyai-echo && mkdir -p "$root/joyecho" \
    && curl -fsSL --retry 3 "https://codeload.github.com/RealRebelAI/ComfyUI_JoyAI_Echo_GGUF_Nodes/tar.gz/$JOYAI_ECHO_GGUF_NODES_REVISION" -o /tmp/echo-base.tgz \
    && curl -fsSL --retry 3 "https://codeload.github.com/jlucasmcrell/joyai-echo-multishot-patch/tar.gz/$JOYAI_ECHO_MULTISHOT_REVISION" -o /tmp/echo-nodes.tgz \
    && echo '8cb6b190d22453b26b1255243578c681b840f3245137778f09936283aa8c32c5  /tmp/echo-base.tgz' | sha256sum -c - \
    && echo 'cd3d9322c98f11577c9b8097246c6d1d1b86db57e18b96293e22457085e9dba3  /tmp/echo-nodes.tgz' | sha256sum -c - \
    && cd "$root/joyecho" \
    && tar -xzf /tmp/echo-base.tgz --strip-components=1 --wildcards \
        '*/libs' '*/configs' '*/gemma_assets/*.json' '*/rebels_gguf_dit.py' '*/README.md' \
    && mv README.md README-base.md \
    && tar -xzf /tmp/echo-nodes.tgz --strip-components=1 --wildcards \
        '*/libs' '*/gemma_assets/*.json' '*/nodes.py' '*/rebels_loaders.py' '*/joyecho_*.py' '*/README.md' \
    && ln -s /opt/tianyi/nava/deps/torchaudio* "$root/" \
    && sed -i -e 's/torch\.cuda/torch.npu/g; s/"cuda"/"npu"/g' \
        -e 's/fork_rng(devices=/fork_rng(device_type="npu", devices=/' nodes.py rebels_loaders.py \
    && sed -i -e '/^import torch$/a from folder_paths import get_output_directory' \
        -e 's@os.path.dirname(os.path.abspath(__file__)), "cond_cache"@get_output_directory(), "cond_cache"@' nodes.py \
    && sed -i -e '/^import torch$/a from tianyi.platforms.Ascend_910B.joyai_echo_surgical.ops import EchoNoise' \
        -e 's/# Initialize with noise/noise = EchoNoise(seed)/' \
        -e '/^class BidirectionalAVInferencePipeline:/,$s/torch.randn_like(/noise.like(/g' \
        -e 's/torch.randn(/noise(/g' libs/ltx_distillation/inference/bidirectional_pipeline.py \
    && sed -i -e '/^import torch$/a from tianyi.platforms.Ascend_910B.joyai_echo_surgical.ops import attention' \
        -e 's/torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)/attention(q, k, v, mask)/' \
        libs/ltx_core/model/transformer/attention.py \
    && rm /tmp/echo-base.tgz /tmp/echo-nodes.tgz /tmp/joyai-echo-gguf.env

ARG SEEDVR2_COMFY_REVISION=4490bd1f482e026674543386bb2a4d176da245b9
COPY ascend910b/seedvr2-comfy.patch /tmp/
RUN root=/opt/tianyi/seedvr2-comfy \
    && mkdir -p "$root/bin" \
    && curl -fsSL --retry 3 "https://codeload.github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tar.gz/$SEEDVR2_COMFY_REVISION" -o /tmp/seedvr2.tgz \
    && echo '73ebee9da0bfa6876613e23a5f898ebd72ea938eb1d26d9322063172bfb788be  /tmp/seedvr2.tgz' | sha256sum -c - \
    && tar -xzf /tmp/seedvr2.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/inference_cli.py' '*/configs_7b/*' '*/src/*' '*/pos_emb.pt' '*/neg_emb.pt' \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/seedvr2-comfy.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" rotary-embedding-torch==0.8.8 \
    && ln -s /opt/wan/cv2 "$root/deps/" \
    && ln -s "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$root/bin/ffmpeg" \
    && rm /tmp/seedvr2.tgz /tmp/seedvr2-comfy.patch

COPY seedvr2-still-seeds.patch /tmp/
RUN root=/opt/tianyi/seedvr2-comfy \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/seedvr2-still-seeds.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/stills" \
        rotary-embedding-torch==0.5.3 beartype==0.23.1 \
    && rm /tmp/seedvr2-still-seeds.patch

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/hidream-o1-fp8 \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/HiDream-ai/HiDream-O1-Image/tar.gz/$HIDREAM_O1_REV" -o /tmp/hidream.tgz \
    && echo 'ddbdd9dcbd038f667eaf3ee7bbc6d691cfde472b3aeb86a72a082298adb1d3e0  /tmp/hidream.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hidream.tgz -C "$root" --strip-components=1 --wildcards '*/LICENSE' '*/models/*.py' \
    && sed -i 's/"use_flash_attn": True,/"use_flash_attn": False,/' "$root/models/pipeline.py" \
    && rm /tmp/hidream.tgz /tmp/model-sources.env

# The i1258 generator uses Qwen2.5-VL with Transformers 4.51 from /opt/wan.
COPY model-sources.env ascend910b/step1x-i1258.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/step1x-i1258 && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/stepfun-ai/Step1X-Edit/tar.gz/$STEP1X_I1258_REVISION" -o /tmp/step1x.tgz \
    && echo 'a692313c666d8bb875ed020117ead7b89c32b27dc68338663218cd197449e4ce  /tmp/step1x.tgz' | sha256sum -c - \
    && tar -xzf /tmp/step1x.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/inference.py' '*/sampling.py' '*/modules/*.py' \
        '*/library/custom_offloading_utils.py' '*/library/device_utils.py' \
    && sed -i '/^def main()/,$d' "$root/inference.py" \
    && sed -i '/^class Qwen25VL_7b_Embedder_backup(/,$d; s/torch.cuda.current_device()/self.device/g; s/\.to("cuda")/.to(self.device)/g; s/cuda/npu/g' "$root/modules/conditioner.py" \
    && patch -l -p1 --fuzz=0 -d "$root" < /tmp/step1x-i1258.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root" \
        einops==0.8.1 qwen-vl-utils==0.0.10 safetensors==0.4.5 pillow==11.1.0 \
    && rm /tmp/step1x.tgz /tmp/step1x-i1258.patch /tmp/model-sources.env

COPY model-sources.env /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/bonsai && mkdir -p "$root" \
    && url="https://raw.githubusercontent.com/PrismML-Eng/image-studio/$BONSAI_STUDIO_REVISION" \
    && curl -fsSL --retry 3 "$url/LICENSE" -o "$root/LICENSE" \
    && curl -fsSL --retry 3 "$url/backend_gpu/diffusion_klein.py" -o "$root/diffusion_klein.py" \
    && echo "724164611ef03949d2c2c4ed37ee7834c2e54941a8654691bb18a03a5ea38775  $root/diffusion_klein.py" | sha256sum -c - \
    && sed -i 's/Flux2Pipeline\._unpack_latents_with_ids(latents, latent_ids)/latents.transpose(1, 2).reshape(1, 128, h_lat \/\/ 2, w_lat \/\/ 2)/' "$root/diffusion_klein.py" \
    && rm /tmp/model-sources.env

ARG LIVE2DIFF_REVISION=e40aa03a9a9d17f1232fd7a4566b3ee793e6893f
ARG LIVE2DIFF_MIDAS_REVISION=2ae1545ad6941cc854c30675b2053fb8b7426aa7
COPY live2diff-entry.patch ascend910b/live2diff.patch /tmp/
RUN root=/opt/tianyi/live2diff \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/open-mmlab/Live2Diff/tar.gz/$LIVE2DIFF_REVISION" -o /tmp/live2diff.tgz \
    && echo "8d94eae6bb1770c482dde53c1d53b1600b95e76b5f830307c62dbf981adc42e4  /tmp/live2diff.tgz" | sha256sum -c - \
    && tar xzf /tmp/live2diff.tgz -C "$root" --strip-components=1 --wildcards '*/live2diff' '*/configs/base_config.yaml' '*/test.py' '*/LICENSE' \
    && curl -fsSL --retry 3 "https://codeload.github.com/lewiji/MiDaS/tar.gz/$LIVE2DIFF_MIDAS_REVISION" -o /tmp/live2diff-midas.tgz \
    && echo "a521b8398b2698a3a8f77e029cd135673462c83c0f133c931392f4d8705f860e  /tmp/live2diff-midas.tgz" | sha256sum -c - \
    && tar xzf /tmp/live2diff-midas.tgz -C "$root/live2diff/MiDaS" --strip-components=1 --wildcards '*/midas' '*/LICENSE' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/live2diff-entry.patch \
    && mv "$root/test.py" "$root/live2diff_runner.py" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/live2diff.patch \
    && rm /tmp/live2diff.tgz /tmp/live2diff-midas.tgz /tmp/live2diff-entry.patch /tmp/live2diff.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" timm==0.6.7 diffusers==0.25.1 \
        accelerate==0.25.0 huggingface-hub==0.24.5 peft==0.10.0 tokenizers==0.19.1 transformers==4.40.2

ARG VIDTOME_REVISION=b87f024a28fdd0ce40251f7ad4b71351d6ab8eeb
COPY vidtome-outputs.patch ascend910b/vidtome.patch /tmp/
RUN root=/opt/tianyi/vidtome/vidtome \
    && mkdir -p "$root" \
    && for file in README.md config_utils.py controlnet_utils.py generate.py invert.py merge.py patch.py pnp_utils.py utils.py; do \
        curl -fsSL --retry 3 "https://huggingface.co/jadechoghari/VidToMe/resolve/$VIDTOME_REVISION/$file" -o "$root/$file" || exit 1; \
    done \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vidtome-outputs.patch \
    && sed -i 's/torch\.cuda\./torch.npu./g; s/"cuda"/"npu"/g' "$root"/*.py \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/vidtome.patch \
    && rm /tmp/vidtome-outputs.patch /tmp/vidtome.patch

FROM ascend_env AS ascend_media
COPY --from=ascend_base / /

ARG WAN21_COMFY_VERSION=v0.3.18
ARG WAN21_WRAPPER_REVISION=4ce7e41492822e25f513f219ae11b1e0ff204b2a
ARG WAN21_VHS_REVISION=565208bfe0a8050193ae3c8e61c96b6200dd9506
COPY wan21-wrapper-scaled-fp8.patch wan21-wrapper-LICENSE ascend910b/wan21-wrapper.patch /tmp/
RUN root=/opt/tianyi/wan21-wrapper \
    && wrapper="$root/wan21_nodes" \
    && mkdir -p "$root/ComfyUI" "$wrapper" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/$WAN21_COMFY_VERSION" \
        | tar -xz --strip-components=1 -C "$root/ComfyUI" \
    && curl -fsSL --retry 3 "https://codeload.github.com/kijai/ComfyUI-WanVideoWrapper/tar.gz/$WAN21_WRAPPER_REVISION" \
        | tar -xz --strip-components=1 -C "$wrapper" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Kosinkadink/ComfyUI-VideoHelperSuite/tar.gz/$WAN21_VHS_REVISION" \
        | tar -xz --strip-components=1 -C "$wrapper" "ComfyUI-VideoHelperSuite-$WAN21_VHS_REVISION/video_formats/h264-mp4.json" \
    && patch --fuzz=0 -p1 -d "$wrapper" < /tmp/wan21-wrapper-scaled-fp8.patch \
    && patch --fuzz=0 -p1 -d "$wrapper" < /tmp/wan21-wrapper.patch \
    && mv /tmp/wan21-wrapper-LICENSE "$wrapper/LICENSE" \
    && rm /tmp/wan21-wrapper*.patch

COPY model-sources.env step1x-cpu-offload.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/step1x-final && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Peyton-Chen/diffusers/tar.gz/$STEP1X_FINAL_REV" -o /tmp/step1x.tar.gz \
    && echo '27ab88b675132931c3543bdadbdf6320f1d4246dd9959cb56ad120009add4d41  /tmp/step1x.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/step1x.tar.gz --strip-components=1 -C "$root" \
        "diffusers-$STEP1X_FINAL_REV/src/diffusers" "diffusers-$STEP1X_FINAL_REV/LICENSE" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/step1x-cpu-offload.patch \
    && rm /tmp/step1x.tar.gz /tmp/step1x-cpu-offload.patch /tmp/model-sources.env

ARG SEINE_REVISION=bd8d519ef4e7ce761f0b1064f906bb96f4cd3ebe
COPY seine-output-path.patch ascend910b/seine.patch /tmp/
RUN root=/opt/tianyi/seine && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Vchitect/SEINE/tar.gz/$SEINE_REVISION" -o /tmp/seine.tgz \
    && echo '42fcf43375a0987ac1fb32acb8df836b65d4bd4e05bdbe808f434c7ecda78cf2  /tmp/seine.tgz' | sha256sum -c - \
    && tar -xzf /tmp/seine.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/utils.py' '*/models' '*/diffusion' '*/sample_scripts' '*/datasets' \
    && cd "$root" && touch datasets/__init__.py \
    && sed -i 's/\r$//' models/clip.py models/attention.py diffusion/gaussian_diffusion.py sample_scripts/with_mask_sample.py \
    && patch -l --fuzz=0 -p1 < /tmp/seine-output-path.patch \
    && patch -l --fuzz=0 -p1 < /tmp/seine.patch \
    && rm /tmp/seine.tgz /tmp/seine-output-path.patch /tmp/seine.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" natsort==8.4.0 rotary-embedding-torch==0.3.5

COPY model-sources.env step1x-cpu-offload.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/step1x-preview && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Peyton-Chen/diffusers/tar.gz/$STEP1X_PREVIEW_REV" -o /tmp/step1x.tar.gz \
    && echo 'ccfedc1272965d927fbdaf8929368c8b6a17eee22ac059065123bad254fdabbe  /tmp/step1x.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/step1x.tar.gz --strip-components=1 -C "$root" \
        "diffusers-$STEP1X_PREVIEW_REV/src/diffusers" "diffusers-$STEP1X_PREVIEW_REV/LICENSE" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/step1x-cpu-offload.patch \
    && rm /tmp/step1x.tar.gz /tmp/step1x-cpu-offload.patch /tmp/model-sources.env

COPY video-sources.env /tmp/
RUN . /tmp/video-sources.env && root=/opt/tianyi/allegro && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/rhymes-ai/Allegro/tar.gz/$ALLEGRO_REVISION" -o /tmp/allegro.tgz \
    && echo '40aaa2eaa878a7f10e9e615491f175c58a244b221213fe9a32187ad8a166ca54  /tmp/allegro.tgz' | sha256sum -c - \
    && tar -xzf /tmp/allegro.tgz --strip-components=1 -C "$root" --wildcards \
        '*/single_inference_ti2v.py' '*/allegro/models' '*/allegro/pipelines' '*/LICENSE.txt' '*/NOTICE' \
    && rm /tmp/allegro.tgz /tmp/video-sources.env

COPY model-sources.env seedvr2-a100.patch seedvr2_attention.py ascend910b/seedvr2.patch /tmp/
RUN . /tmp/model-sources.env \
    && root=/opt/tianyi/seedvr2 \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ByteDance-Seed/SeedVR/tar.gz/$SEEDVR2_REVISION" -o /tmp/seedvr2.tgz \
    && echo 'aeaed7c661f4c3804c71542bbf7ce6c45c103e5f62caf917c2d2ab6e8a29dc98  /tmp/seedvr2.tgz' | sha256sum -c - \
    && tar -xzf /tmp/seedvr2.tgz -C "$root" --strip-components=1 --wildcards \
        '*/LICENSE' '*/common/*' '*/configs_7b/*' '*/data/*' '*/models/*' '*/projects/*' '*/pos_emb.pt' '*/neg_emb.pt' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/seedvr2-a100.patch \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/seedvr2.patch \
    && mv /tmp/seedvr2_attention.py "$root/" \
    && sed -i "s|__inherit__: models/|__inherit__: $root/models/|" "$root/configs_7b/main.yaml" \
    && rm /tmp/seedvr2.tgz /tmp/seedvr2-a100.patch /tmp/seedvr2.patch /tmp/model-sources.env \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" rotary-embedding-torch==0.5.3 beartype==0.18.5

# The shape pipeline exports meshes directly and skips the optional PyMeshLab reducers.
RUN --mount=type=bind,source=model-sources.env,target=/tmp/model-sources.env \
    . /tmp/model-sources.env \
    && root=/opt/tianyi/hunyuan3d2 && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2/tar.gz/$HUNYUAN3D_2_REVISION" -o /tmp/hunyuan3d2.tgz \
    && echo '52b7c9647e457f9b4055e3488e06e675117eae01d6c48b28d8ec1b869a697b2c  /tmp/hunyuan3d2.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hunyuan3d2.tgz --strip-components=1 -C "$root" --wildcards \
        '*/hy3dgen/__init__.py' '*/hy3dgen/shapegen' '*/LICENSE' '*/NOTICE' \
    && sed -i '/^from \.postprocessors import /d' "$root/hy3dgen/shapegen/__init__.py" \
    && rm /tmp/hunyuan3d2.tgz \
    && root=/opt/tianyi/hunyuan3d21 && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tar.gz/$HUNYUAN3D_21_REVISION" -o /tmp/hunyuan3d21.tgz \
    && echo 'c26df8019841e8715095e680ba72907a515c101a95ad0d4c6ba0553e8b5732b6  /tmp/hunyuan3d21.tgz' | sha256sum -c - \
    && tar -xzf /tmp/hunyuan3d21.tgz --strip-components=1 -C "$root" --wildcards --no-wildcards-match-slash \
        '*/hy3dshape/hy3dshape' '*/hy3dshape/LICENSE' '*/LICENSE' '*/Notice.txt' \
    && sed -i '/^from \.postprocessors import /d' "$root/hy3dshape/hy3dshape/__init__.py" \
    && rm /tmp/hunyuan3d21.tgz

RUN --mount=type=bind,source=ascend910b/z-image-rope.patch,target=/tmp/z-image-rope.patch \
    patch -d /usr/local/lib/python3.10/site-packages -p1 --no-backup-if-mismatch --fuzz=0 < /tmp/z-image-rope.patch \
    && patch -d /opt/sd1 -p1 --fuzz=0 < /tmp/z-image-rope.patch \
    && patch -d /opt/kleinkv -p1 --no-backup-if-mismatch --fuzz=0 < /tmp/z-image-rope.patch \
    && patch -d /opt/klein039 -p1 --no-backup-if-mismatch --fuzz=0 < /tmp/z-image-rope.patch \
    && python -m pip install --no-cache-dir --no-deps --target /opt/tianyi/sdnq sdnq==0.2.6

RUN mkdir /opt/cogvideox040 \
    && ln -s /opt/kleinkv/diffusers* /opt/flux/peft* /opt/comfy/sentencepiece* \
        /opt/wan/imageio /opt/wan/imageio-*.dist-info /opt/tianyi/spatialedit/tokenizers* \
        /opt/tianyi/spatialedit/huggingface_hub* /opt/cogvideox040/

COPY boogu.env ascend910b/boogu.patch /tmp/
RUN . /tmp/boogu.env && root=/opt/tianyi/boogu \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/boogu-project/Boogu-Image/tar.gz/$BOOGU_REVISION" -o /tmp/boogu.tgz \
    && echo "20841f9d7d63bb7005d780217cb6a4136946329a834f8687e9406fb4b927bffd  /tmp/boogu.tgz" | sha256sum -c - \
    && tar -xzf /tmp/boogu.tgz --strip-components=1 -C "$root" --wildcards '*/boogu' '*/LICENSE' \
    && patch --fuzz=0 -p1 -d "$root" < /tmp/boogu.patch \
    && ln -s /opt/tianyi/spatialedit/tokenizers* /opt/tianyi/spatialedit/huggingface_hub* "$root/" \
    && rm /tmp/boogu.env /tmp/boogu.tgz /tmp/boogu.patch

ARG COGVIDEO_SAT_REVISION=7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2
COPY cogvideo-sat-a100.patch sat0412-lazy-training.patch ascend910b/cogvideo-sat.patch /tmp/
RUN root=/opt/tianyi/cogvideo-sat \
    && source="CogVideo-$COGVIDEO_SAT_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/zai-org/CogVideo/tar.gz/$COGVIDEO_SAT_REVISION" -o /tmp/cogvideo-sat.tar.gz \
    && echo "cae290c7a2db4faa3235844d6151d80473a9154cd0be61156abe293f3ac3316b  /tmp/cogvideo-sat.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/cogvideo-sat.tar.gz -C "$root" --strip-components=1 "$source/LICENSE" "$source/sat" \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/cogvideo-sat-a100.patch \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/cogvideo-sat.patch \
    && python -m pip install --no-cache-dir --no-deps --target "$root/deps" \
        SwissArmyTransformer==0.4.12 pytorch-lightning==2.4.0 beartype==0.19.0 tensorboardX==2.6.2.2 \
    && patch --fuzz=0 -d "$root/deps" -p1 < /tmp/sat0412-lazy-training.patch \
    && ln -s /opt/tianyi/arm-nss/torchmetrics /opt/tianyi/arm-nss/lightning_utilities \
        /opt/tianyi/flashdreams/triton "$root/deps/" \
    && rm /tmp/cogvideo-sat*.patch /tmp/cogvideo-sat.tar.gz /tmp/sat0412-lazy-training.patch

COPY video-sources.env ltx-distilled-core.patch /tmp/
RUN . /tmp/video-sources.env \
    && root=/opt/tianyi/ltx-distilled-gguf/ltx_distilled \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/Lightricks/ComfyUI-LTXVideo/tar.gz/$LTX_DISTILLED_NODES_REVISION" -o /tmp/ltx-distilled.tgz \
    && echo "4ea636408b3c0f639800b60b9fcefbc469c77a828938093d32e12ab7d4164e44  /tmp/ltx-distilled.tgz" | sha256sum -c - \
    && tar -xzf /tmp/ltx-distilled.tgz --strip-components=1 -C "$root" --wildcards \
        '*/LICENSE' '*/__init__.py' '*/easy_samplers.py' '*/film_grain.py' '*/guide.py' '*/latent_adain.py' \
        '*/latent_upsampler.py' '*/latents.py' '*/nodes_registry.py' '*/stg.py' '*/tiled_sampler.py' '*/presets/*.json' \
    && patch --fuzz=0 -d "$root" -p1 < /tmp/ltx-distilled-core.patch \
    && rm "$root/__init__.py" /tmp/ltx-distilled.tgz /tmp/ltx-distilled-core.patch /tmp/video-sources.env

COPY video-sources.env ltx097-control-core.patch ascend910b/install-ltx.sh /tmp/
RUN bash /tmp/install-ltx.sh && rm /tmp/video-sources.env /tmp/ltx097-control-core.patch /tmp/install-ltx.sh
COPY ascend910b/ltx-iclora.py /opt/tianyi/ltx-workflow-nodes/LTXVideo/__init__.py

RUN mkdir /opt/wan-i2v \
    && ln -s /opt/peft017/peft* /opt/wan/imageio* /opt/wan/cv2 /opt/wan/timm /opt/wan-i2v/

RUN echo 'torchao==0.15.0 --hash=sha256:1cbe813201314ba6329a650a76944502f3e8ec4b1b44523f3f48676810d8d1f6' \
    | python -m pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes --target /opt/torchao015 -r /dev/stdin

ARG LINGBOT_NF4_REVISION=12a8e992005c076c14e2387d5ae9bb4cf25c05d5
COPY ascend910b/lingbot-nf4.patch /tmp/
RUN root=/opt/tianyi/lingbot-nf4 \
    && source="https://huggingface.co/cahlen/lingbot-world-base-cam-nf4/resolve/$LINGBOT_NF4_REVISION" \
    && mkdir -p "$root/wan/configs" "$root/wan/modules" "$root/wan/utils" && cd "$root" \
    && files="generate_prequant.py wan/configs/wan_i2v_A14B.py wan/configs/shared_config.py \
        wan/modules/model.py wan/modules/t5.py wan/modules/tokenizers.py wan/modules/vae2_1.py \
        wan/utils/cam_utils.py wan/utils/fm_solvers_unipc.py" \
    && for file in $files; do curl -fsSL --retry 3 "$source/$file" -o "$file" || exit 1; done \
    && test "$(cat $files | sha256sum | cut -d' ' -f1)" = "437175e9deb44d549fc55552c5b7520e24a32fa83ca6915307d65959689201b9" \
    && touch wan/__init__.py wan/modules/__init__.py wan/configs/__init__.py wan/utils/__init__.py \
    && patch --fuzz=0 -p1 < /tmp/lingbot-nf4.patch \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth . \
    && rm /tmp/lingbot-nf4.patch

ARG LINGBOT_COMFY_REVISION=731856c050fb097101030cf467b59f11d43ca015
COPY ascend910b/lingbot-comfy.patch /tmp/
RUN root=/opt/tianyi/lingbot-comfy \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/RealRebelAI/ComfyUI_Rebels_LingBot/tar.gz/$LINGBOT_COMFY_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/ComfyUI_Rebels_LingBot' '*/README.md' \
    && mv "$root/README.md" "$root/ComfyUI_Rebels_LingBot/README.md" \
    && cp /usr/share/common-licenses/Apache-2.0 "$root/ComfyUI_Rebels_LingBot/LICENSE-LINGBOT-VIDEO.txt" \
    && patch -p1 --fuzz=0 -d "$root/ComfyUI_Rebels_LingBot" < /tmp/lingbot-comfy.patch \
    && rm /tmp/lingbot-comfy.patch

ARG LINGBOT_WORLD_V2_COMFY_REVISION=f310acc1109e7af447d5c6efb94f29fe746408a1
COPY ascend910b/lingbot-world-v2-comfy.patch /tmp/
RUN root=/opt/tianyi/lingbot-world-v2-comfy \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/RealRebelAI/Rebels_LingBot-World-V2_GGUF_ComfyUI/tar.gz/$LINGBOT_WORLD_V2_COMFY_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/ComfyUI_Rebels_LingBotWorld' '*/README.md' \
    && mv "$root/README.md" "$root/ComfyUI_Rebels_LingBotWorld/README.md" \
    && curl -fsSL "https://raw.githubusercontent.com/Robbyant/lingbot-world-v2/1895d300d8ac936401689b26389f51cbd36530eb/LICENSE.txt" \
        -o "$root/ComfyUI_Rebels_LingBotWorld/LICENSE-WAN.txt" \
    && python -m pip install --no-cache-dir --no-deps --target "$root" gguf==0.19.0 \
    && ln -s /opt/insightface/easydict /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && patch -p1 --fuzz=0 -d "$root/ComfyUI_Rebels_LingBotWorld" < /tmp/lingbot-world-v2-comfy.patch \
    && rm /tmp/lingbot-world-v2-comfy.patch

ARG DREAMX_WORLD_REVISION=a1f4c6e5e45600718e5236955f2e0702e53fc275
COPY ascend910b/dreamx-world.patch /tmp/
RUN root=/opt/tianyi/dreamx-world \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/AMAP-ML/DreamX-World/tar.gz/$DREAMX_WORLD_REVISION" -o /tmp/dreamx-world.tgz \
    && tar -xzf /tmp/dreamx-world.tgz -C "$root" --strip-components=1 --wildcards \
        '*/inference_ar_forcing.py' '*/configs/dreamx-ar' '*/configs/wan2.2' \
        '*/pipeline' '*/utils' '*/wan' '*/models' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/dreamx-world.patch \
    && ln -s /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/dreamx-world.tgz /tmp/dreamx-world.patch
COPY ascend910b/dreamx_attention.py /opt/tianyi/dreamx-world/wan/modules/attention.py

COPY ascend910b/dreamx-world-cam.patch /tmp/
RUN patch -p1 --fuzz=0 -d /opt/tianyi/dreamx-world < /tmp/dreamx-world-cam.patch \
    && rm /tmp/dreamx-world-cam.patch

ARG VIDEOCOF_REVISION=f45b8009616b3ef8e2024a7da585249b4c74fc2b
COPY videocof.patch ascend910b/videocof-910b.patch /tmp/
RUN root=/opt/tianyi/videocof \
    && source="VideoCoF-$VIDEOCOF_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL "https://codeload.github.com/knightyxp/VideoCoF/tar.gz/$VIDEOCOF_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/LICENSE" "$source/fast_infer.py" \
            "$source/config/wan2.1/wan_civitai.yaml" "$source/videox_fun" "$source/metric/compute_clip_score.py" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/videocof.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/videocof-910b.patch \
    && ln -s /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/videocof*.patch

ARG UNIANIMATE_REVISION=61d882c25385042f0cf5bcdaf6853238d9756d68
COPY unianimate-dwpose.patch ascend910b/unianimate-910b.patch /tmp/
RUN root=/opt/tianyi/unianimate \
    && source="UniAnimate-DiT-$UNIANIMATE_REVISION" \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/ali-vilab/UniAnimate-DiT/tar.gz/$UNIANIMATE_REVISION" \
        | tar xz -C "$root" --strip-components=1 "$source/diffsynth" "$source/dwpose" "$source/run_align_pose.py" "$source/setup.py" \
    && curl -fsSL --retry 3 "https://raw.githubusercontent.com/modelscope/DiffSynth-Studio/d3936694ca81bc7f8bfc6038e4a3eb087447cfac/LICENSE" -o "$root/LICENSE-DiffSynth" \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/unianimate-dwpose.patch \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/unianimate-910b.patch \
    && ln -s /opt/pixart/ftfy /opt/pixart/wcwidth "$root/" \
    && rm /tmp/unianimate-*.patch

RUN mkdir /opt/flux036 \
    && ln -s /opt/sd1/diffusers* /opt/flux/peft* /opt/tianyi/spatialedit/tokenizers* \
        /opt/comfy/sentencepiece* /opt/flux036/

COPY video-sources.env ascend910b/skyreels.patch skyreels/load-shards.patch skyreels/i2v-offload.patch /tmp/
RUN . /tmp/video-sources.env \
    && root=/opt/tianyi/skyreels \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/SkyworkAI/SkyReels-V2/tar.gz/$SKYREELS_V2_REVISION" \
        | tar xz -C "$root" --strip-components=1 --wildcards '*/skyreels_v2_infer' '*/generate_video.py' '*/LICENSE.txt' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/skyreels.patch \
    && cp -a "$root" "$root-i2v-offload" \
    && sed 's/torch\.cuda\.empty_cache()/torch.npu.empty_cache()/g' /tmp/load-shards.patch \
        | patch -p1 --fuzz=0 --no-backup-if-mismatch -d "$root-i2v-offload" \
    && patch -p1 --fuzz=0 --no-backup-if-mismatch -d "$root-i2v-offload" < /tmp/i2v-offload.patch \
    && rm /tmp/skyreels.patch /tmp/load-shards.patch /tmp/i2v-offload.patch /tmp/video-sources.env

ARG SVI_REVISION=bab066229ea530a09587bed52c41ed6089bd509f
COPY ascend910b/svi-wan22.patch /tmp/
RUN root=/opt/tianyi/svi-wan22 \
    && mkdir -p "$root" \
    && curl -fsSL --retry 3 "https://codeload.github.com/vita-epfl/Stable-Video-Infinity/tar.gz/$SVI_REVISION" -o /tmp/svi.tgz \
    && echo 'f881855c22ac36df5f6a08762ae9e5a6b543a556f243c12076e14a48dd0e8a24  /tmp/svi.tgz' | sha256sum -c - \
    && tar xzf /tmp/svi.tgz -C "$root" --strip-components=1 --wildcards '*/diffsynth' '*/LICENSE' \
    && patch -p1 --fuzz=0 -d "$root" < /tmp/svi-wan22.patch \
    && rm /tmp/svi.tgz /tmp/svi-wan22.patch

# Pusa Wan2.2 keeps RoPE in complex128 on the host. Share the Wan2.1 source tree.
FROM ascend_adapters AS ascend_video_adapters
RUN --mount=type=bind,from=ascend_base,source=/opt/tianyi/pusa,target=/tmp/pusa \
    --mount=type=bind,source=ascend910b/pusa-wan22.patch,target=/tmp/pusa-wan22.patch \
    root=/opt/adapters/pusa-wan22 \
    && mkdir -p "$root/diffsynth" \
    && cd /tmp/pusa/diffsynth \
    && cp ../LICENSE "$root/" \
    && cp --parents configs/__init__.py configs/model_config.py data/__init__.py data/video.py \
        models/__init__.py models/model_manager.py models/model_manager_wan22.py models/lora.py models/utils.py models/wan_video_*.py \
        pipelines/__init__.py pipelines/base.py pipelines/wan22_video_pusa_multi_frames.py \
        prompters/__init__.py prompters/base_prompter.py prompters/wan_prompter.py \
        schedulers/__init__.py schedulers/flow_match_pusa_v2v.py vram_management/*.py "$root/diffsynth/" \
    && cd "$root/diffsynth" \
    && printf '%s\n' 'from .models.model_manager_wan22 import ModelManagerWan22' \
        'from .pipelines.wan22_video_pusa_multi_frames import Wan22VideoPusaMultiFramesPipeline' \
        'from .data.video import save_video' > __init__.py \
    && sed -i '/^from \.downloader/,/^from \.\.configs\.model_config/ { /^from \.lora\|^from \.\.configs/!d; }' models/model_manager_wan22.py \
    && patch -l --fuzz=0 -d "$root" -p1 < /tmp/pusa-wan22.patch

RUN --mount=type=bind,source=video-sources.env,target=/tmp/video-sources.env \
    --mount=type=bind,source=ascend910b/turbowan.patch,target=/tmp/turbowan.patch \
    . /tmp/video-sources.env \
    && root=/opt/adapters/turbodiffusion/src && mkdir -p "$root" \
    && source="TurboDiffusion-$TURBODIFFUSION_REVISION" && td="$source/turbodiffusion" \
    && curl -fsSL --retry 4 --retry-all-errors "https://codeload.github.com/thu-ml/TurboDiffusion/tar.gz/$TURBODIFFUSION_REVISION" -o /tmp/turbodiffusion.tgz \
    && echo '828ead93e17d1f30f6a1f2d9d21cad691b5320d764ae76fbe43a8c7da8c76b57  /tmp/turbodiffusion.tgz' | sha256sum -c - \
    && tar -xzf /tmp/turbodiffusion.tgz --strip-components=1 -C "$root" \
        "$source/LICENSE" "$td/SLA/core.py" "$td/inference/modify_model.py" "$td/inference/wan2.2_i2v_infer.py" \
        "$td/rcm/networks/wan2pt2.py" "$td/rcm/tokenizers/interface.py" "$td/rcm/tokenizers/wan2pt1.py" \
        "$td/rcm/utils/umt5.py" "$td/rcm/datasets/utils.py" \
    && patch -l --fuzz=0 -p1 -d "$root/turbodiffusion" < /tmp/turbowan.patch \
    && rm /tmp/turbodiffusion.tgz

FROM ascend_media AS ascend_inference
COPY --from=ascend_video_adapters /opt/adapters/ /opt/tianyi/
