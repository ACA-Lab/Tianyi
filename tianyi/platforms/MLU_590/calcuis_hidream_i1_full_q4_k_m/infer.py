"""Generate images with calcuis HiDream-I1 Full Q4_K_M on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

MODEL = Path(__file__).resolve().parents[3] / "models/calcuis_hidream_i1_full_q4_k_m"
RUNTIME = Path("/opt/tianyi/calcuis-hidream")


def load_workflow(config):
    config["custom_nodes"][0] = str(RUNTIME / "nodes")
    config["server_args"] += [
        "--use-pytorch-cross-attention",
        "--front-end-root",
        str(RUNTIME / "frontend"),
    ]
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
