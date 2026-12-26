"""Edit an image with the FireRed-Image-Edit-1.1 Q4_K_M checkpoint."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/firered_image_edit_1_1_gguf"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/firered-gguf/custom_nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
        load_workflow=load_workflow,
        prepare_adapter=headless_server,
        copy_input=True,
    )
