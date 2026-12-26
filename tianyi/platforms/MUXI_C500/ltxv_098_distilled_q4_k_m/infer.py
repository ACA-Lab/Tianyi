"""Animate a reference image with the two-stage LTX-Video 0.9.8 graph on C500."""

import json
import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_098_distilled_q4_k_m import infer

MODEL = Path(infer.__file__).resolve().parent


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/ltx-distilled-nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="1206",
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1599",
        output_key="gifs",
        copy_input=True,
        load_workflow=load_workflow,
        server_args=[
            "--disable-dynamic-vram",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "12",
            "--bf16-unet",
            "--bf16-vae",
            "--fp16-text-enc",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "KJNodes",
            "LTXVideo",
            "VideoHelperSuite",
        ],
    )
