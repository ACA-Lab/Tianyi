"""Generate images with Illustrious v1.1.0 on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.illustrious_v110 import infer


def load_workflow(config):
    config["custom_nodes"] = str(Path(__file__).with_name("nodes"))
    graph = Path(infer.__file__).with_name("workflow.json")
    return config, json.loads(graph.read_text())


if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "2",
        __doc__,
        load_workflow=load_workflow,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
        extra_server_args=(
            "--use-pytorch-cross-attention",
            "--disable-dynamic-vram",
            "--fp16-unet",
            "--fp16-text-enc",
            "--bf16-vae",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "illustrious_c500",
        ),
    )
