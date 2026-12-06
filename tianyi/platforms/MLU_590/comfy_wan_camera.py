"""Run Wan camera-motion LoRAs with their published ComfyUI graph."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def prepare_server(work, config):
    if os.environ.get("TIANYI_MLU_WAN_CAMERA_LOW_VRAM") == "1":
        config["server_args"] = [
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "12",
        ]
    config["server_args"].append("--disable-all-custom-nodes")
    headless_server(work, config)


def run(model, description, *, format_prompt=str):
    run_image_to_video(
        MODELS / model,
        description,
        image_node="9",
        prompt_node="5",
        seed_nodes=("12",),
        seed_field="seed",
        save_node="15",
        copy_input=True,
        prepare_adapter=prepare_server,
        format_prompt=format_prompt,
    )
