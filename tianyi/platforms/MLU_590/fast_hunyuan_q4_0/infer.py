"""Generate a video with the FastHunyuan Q4_0 workflow on MLU590."""

import json
import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/fast_hunyuan_q4_0"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx-gguf/custom_nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


def prepare(work, config):
    os.environ.update(
        TIANYI_MLU_FAST_HUNYUAN="1",
        TIANYI_MLU_LTX_CNNL_TF32="1",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT="0",
        PYTHONPATH=(
            "/opt/tianyi/comfy-gguf:/opt/tianyi/comfy-ltx-gguf:"
            "/opt/tianyi/comfy-ltx-video:" + os.environ["PYTHONPATH"]
        ),
    )
    config["server_args"].extend(
        (
            "--bf16-unet",
            "--bf16-vae",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "GGUF",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare,
        load_workflow=load_workflow,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(
            encode_webp_h264,
            fps=24,
            preset="veryfast",
            crf=15,
            ffmpeg="/opt/tianyi/ffmpeg71/bin/ffmpeg",
        ),
    )
