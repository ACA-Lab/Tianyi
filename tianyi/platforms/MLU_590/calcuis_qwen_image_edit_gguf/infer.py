"""Edit images with Calcuis Qwen-Image-Edit Q4_K_M on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_qwen_image_edit_gguf"


def load_workflow(config):
    config["custom_nodes"] = "/opt/tianyi/pig-encoder/nodes"
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="78",
        load_workflow=load_workflow,
        prompt_node="76",
        prompt_key="prompt",
        prepare_adapter=headless_server,
        copy_input=True,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="60",
    )
