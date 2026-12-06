"""Animate a reference image with LTX-Video 0.9 2B BF16 on MLU590."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    os.environ["TIANYI_MLU_LTX09"] = "1"
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--bf16-unet",
            "--bf16-vae",
            "--fp16-text-enc",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltx_video_quants_bf16",
        __doc__,
        image_node="15",
        prompt_node="4",
        seed_nodes=("7",),
        save_node="9",
        copy_input=True,
        prepare_adapter=prepare_server,
        encode=partial(encode_frames, fps=25),
    )
