"""Generate Magic Wan Image V2 images through ComfyUI on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL = Path(__file__).resolve().parents[3] / "models/magic_wan_image_v2"


def load_workflow(config):
    config["server_args"] = [
        "--disable-all-custom-nodes",
        "--reserve-vram",
        "2",
        "--async-offload",
        "0",
        "--highvram",
    ]
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.magic_wan_image_v2.server",
    )
