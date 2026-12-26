"""Generate post-apocalyptic video with the LTX 2.3 LoRA on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_post_apocalyptic"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].remove("--lowvram")
    config["server_args"].extend(
        (
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--disable-dynamic-vram",
            "--async-offload",
            "1",
            "--bf16-unet",
            "--fp16-text-enc",
            "--fp32-vae",
        )
    )


if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    run_text_workflow(MODEL, "5", __doc__, prepare_adapter=prepare_server)
