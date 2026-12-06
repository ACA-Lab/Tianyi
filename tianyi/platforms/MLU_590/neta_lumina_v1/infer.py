"""Generate anime images with the Neta Lumina v1.0 ComfyUI checkpoint."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

WORKFLOW = Path(__file__).resolve().parents[3] / "models/neta_lumina_v1/workflow.json"


def load_workflow(config):
    return config, json.loads(WORKFLOW.read_text())


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
    )
