"""Animate a still with HunyuanVideo 1.5 Q4_K_S on MLU590."""

import os

from tianyi.models.hunyuan_video15_720p_i2v_q4_k_s.infer import run
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare(work, config):
    os.environ.update(
        TIANYI_MLU_HUNYUAN_GGUF="1",
        TIANYI_MLU_LTX_CNNL_TF32="1",
        TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT="0",
        ENABLE_FALLBACK_TO_CPU="0",
        ENABLE_MLU_FAIL_FALLBACK="0",
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        PYTHONPATH=(
            "/opt/tianyi/gguf017:/opt/tianyi/calcuis-nodes/ComfyUI-GGUF-main:"
            "/opt/tianyi/comfy-ltx-video:" + os.environ["PYTHONPATH"]
        ),
    )
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    run(
        prepare_adapter=prepare,
        server_module=f"{__package__}.server",
        ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg",
    )
