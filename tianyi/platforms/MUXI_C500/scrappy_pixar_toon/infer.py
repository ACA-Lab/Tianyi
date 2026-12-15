"""Generate a short video with the Scrappy-Doo LTX-2.3 Pixar Toon LoRA on C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

PLATFORM = Path(__file__).resolve().parents[1]
MODEL_DIR = PLATFORM.parents[1] / "models/scrappy_pixar_toon"


def load_workflow(config):
    config["custom_nodes"] = [
        str(PLATFORM / "ltx2_fluid_burst/nodes"),
        str(PLATFORM / "scrappy_pixar_toon/nodes"),
    ]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        load_workflow=load_workflow,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "ancestral.py",
            "ltxav_memory.py",
        ),
    )
