"""Generate images with NetaYume v3.5 Pretrained on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL = Path(__file__).resolve().parents[3] / "models/netayume_v35"


def load_workflow(config):
    config["server_args"].extend(["--disable-dynamic-vram", "--cache-ram", "16", "0"])
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.netayume_v35.server",
    )
