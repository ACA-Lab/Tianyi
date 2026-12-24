"""Generate an 81-frame Wan2.1 clip with the calcuis Q4_K_M checkpoint."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_wan21_t2v_q4_k_m"


def load_workflow(config):
    config["custom_nodes"] = [
        config["custom_nodes"],
        "/opt/tianyi/comfy-gguf/custom_nodes",
    ]
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        headless_server,
        load_workflow=load_workflow,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
    )
