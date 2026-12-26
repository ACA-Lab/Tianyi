"""Generate Stable Diffusion 2.1 Base images through ComfyUI on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL = Path(__file__).resolve().parents[3] / "models/coreml_sd21_base_cuda"


def load_workflow(config):
    config["server_args"] += [
        "--disable-all-custom-nodes",
        "--disable-dynamic-vram",
        "--highvram",
    ]
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.coreml_sd21_base_cuda.server",
    )
