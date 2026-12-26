"""Generate an image with Stable Diffusion 3.5 Large Turbo F16 on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.sd35_large_turbo_f16 import infer

MODEL = Path(infer.__file__).parent


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["7"]["inputs"].update(steps=4, cfg=1.0)
    return config, graph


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
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
