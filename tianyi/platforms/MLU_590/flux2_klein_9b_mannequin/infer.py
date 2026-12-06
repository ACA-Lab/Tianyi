"""Apply the FLUX.2 Klein 9B Mannequin adapter on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/flux2_klein_9b_mannequin"


def load_workflow(config):
    config["server_args"].extend(
        ("--disable-cuda-malloc", "--disable-all-custom-nodes")
    )
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="75:74",
        seed_nodes=("75:73",),
        save_node="9",
        copy_input=True,
        load_workflow=load_workflow,
        prepare_adapter=headless_server,
    )
