"""Edit an RGB image with FLUX.2 Klein 9B True V2 on two MLU590 cards."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/flux2_klein_9b_true_v2"


def load_workflow(config):
    config["server_args"].extend(
        ("--reserve-vram", "2", "--disable-cuda-malloc", "--async-offload", "1")
    )
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["359"]["inputs"]["device"] = "mlu:0"
    graph["152"]["inputs"]["device"] = "mlu:1"
    graph["153"]["inputs"]["device"] = "mlu:1"
    return config, graph


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="385",
        prompt_node="407",
        prompt_key="text",
        seed_nodes=("439",),
        seed_field="noise_seed",
        save_node="999",
        load_workflow=load_workflow,
        prepare_adapter=headless_server,
    )
