"""Run the Calcuis HyVid workflow on MLU590."""

import os

from tianyi.models.calcuis_hyvid_fast_q4_0.infer import run
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare(work, config):
    os.environ.update(
        TIANYI_MLU_HUNYUAN_GGUF="1",
        TIANYI_MLU_LTX_CNNL_TF32="0",
        TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT="0",
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        PYTHONPATH=(
            "/opt/tianyi/gguf017:/opt/tianyi/calcuis-nodes/ComfyUI-GGUF-main:"
            "/opt/tianyi/comfy-ltx-video:" + os.environ["PYTHONPATH"]
        ),
    )
    config["server_args"].extend(
        (
            "--reserve-vram",
            "4",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF-main",
            "calcuis-gguf",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    run(prepare_adapter=prepare)
