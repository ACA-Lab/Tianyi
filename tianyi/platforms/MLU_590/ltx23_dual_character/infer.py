"""Generate video and audio with LTX-2.3 Dual Character on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--bf16-unet", "--fp16-text-enc")
    )


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/ltx23_dual_character"
    run_image_workflow(
        model,
        __doc__,
        image_node="24",
        prompt_node="5",
        seed_nodes=("12",),
        save_node="21",
        copy_input=True,
        prepare_adapter=prepare_server,
    )
