"""Generate a video from text with Wan2.2 TI2V 5B Q6_K on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.wan22_ti2v_5b_q6_k import infer

MODEL = Path(infer.__file__).parent


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["12"]["inputs"]["codec"] = "auto"
    return {**config, "custom_nodes": "/opt/tianyi/wan22-ti2v-gguf/nodes"}, graph


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
    )
