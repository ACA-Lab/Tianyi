FROM python:3.10.20-slim-bookworm

ENV HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# torchvision 0.27.1 requests torch 2.12.1. Keep the torch build paired with torch-npu.
RUN python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu \
        torch==2.12.0+cpu torchvision==0.27.1+cpu
RUN python -m pip install --no-cache-dir torch-npu==2.12.0 diffusers==0.38.0 \
        transformers==4.57.1 accelerate==1.10.1 huggingface-hub==0.36.2 safetensors==0.8.0 \
        pillow==11.3.0 numpy==2.2.6 scipy==1.15.3 scikit-image==0.25.2 \
        attrs decorator protobuf cloudpickle ml-dtypes \
    && python -m pip install --no-cache-dir --no-deps clean-fid==0.1.35
