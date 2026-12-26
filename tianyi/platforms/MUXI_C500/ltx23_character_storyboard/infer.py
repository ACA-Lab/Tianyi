"""Run LTX-2.3 Character Storyboard on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_character_storyboard"


def load_workflow(config):
    config["custom_nodes"] = [
        config["custom_nodes"],
        str(Path(__file__).with_name("nodes")),
    ]
    return config, json.loads((MODEL_DIR / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        load_workflow=load_workflow,
        image_node="24",
        prompt_node="5",
        center_crop=(768, 512),
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "decode.py",
            "storyboard_noise.py",
        ),
    )
