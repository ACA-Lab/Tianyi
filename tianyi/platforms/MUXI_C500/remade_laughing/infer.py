"""Animate a source image with Remade Laughing on MetaX C500."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames

MODEL = Path(__file__).resolve().parents[3] / "models/remade_laughing"


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["48"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": graph["48"]["inputs"]["images"],
            "filename_prefix": "laughing",
        },
    }
    return {**config, "legacy_server": False}, graph


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        load_workflow=load_workflow,
        image_node="18",
        prompt_node="16",
        prompt_key="positive_prompt",
        seed_nodes=("27",),
        seed_field="seed",
        save_node="48",
        copy_input=True,
        encode=partial(encode_frames, fps=16, crf=19),
        server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-WanVideoWrapper",
        ),
    )
