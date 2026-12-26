"""Relight a scene with the Sun Direction LoRA on MLU590."""

import json
import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "klein_sun_direction"


def load_workflow(config):
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
        )
    )
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "0"
    run_image_workflow(
        MODEL,
        __doc__,
        image_node=("167", "174"),
        prompt_node="164",
        seed_nodes=("163",),
        save_node="176",
        copy_input=True,
        prepare_adapter=headless_server,
        load_workflow=load_workflow,
    )
