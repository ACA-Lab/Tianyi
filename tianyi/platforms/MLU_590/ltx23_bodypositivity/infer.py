"""Generate video and audio with LTX-2.3 Bodypositivity on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltx_zoom_control import write_zoom_control
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_bodypositivity"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].remove("--disable-cuda-malloc")
    config["server_args"].extend(("--bf16-unet", "--use-pytorch-cross-attention"))


if __name__ == "__main__":
    os.environ["PATH"] = "/opt/tianyi/ffmpeg44/bin:" + os.environ["PATH"]
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="8",
        prompt_node="5",
        seed_nodes=("16",),
        save_node="26",
        prepare_video=write_zoom_control,
        prepare_adapter=prepare_server,
    )
