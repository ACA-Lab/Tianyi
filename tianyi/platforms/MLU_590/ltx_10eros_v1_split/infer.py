"""Animate a reference image with LTX 2.3 10Eros v1 FP8 Split on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_10eros_v1_split"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_SPLIT_FP8"] = "1"
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="8",
        prompt_node="4",
        copy_input=True,
        prepare_adapter=prepare_server,
    )
