"""Generate an image with the four-step FLUX.1 Schnell–Dev FP8 workflow."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.flux_schnell_dev_merged_fp8 import infer

MODEL_DIR = Path(infer.__file__).resolve().parent


def four_step_workflow(config):
    graph = json.loads((MODEL_DIR / "workflow.json").read_text())
    graph["5"]["inputs"]["steps"] = 4
    return config, graph


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "2",
        __doc__,
        load_workflow=four_step_workflow,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
    )
