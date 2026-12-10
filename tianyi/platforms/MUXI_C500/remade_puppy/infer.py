"""Animate a reference image with Remade Puppy on MetaX C500."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.png_video import encode_frames
from tianyi.models.remade_puppy.infer import add_trigger

MODEL = Path(__file__).resolve().parents[3] / "models/remade_puppy"


def load_workflow(config):
    graph = json.loads((MODEL / "workflow.json").read_text())
    graph["14"] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": graph["14"]["inputs"]["images"],
            "filename_prefix": "video",
        },
    }
    del graph["15"]
    return config, graph


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        load_workflow=load_workflow,
        image_node="9",
        prompt_node="5",
        format_prompt=add_trigger,
        copy_input=True,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        encode=partial(encode_frames, fps=16),
        server_args=[
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
            "--lowvram",
            "--disable-async-offload",
            "--reserve-vram",
            "8",
        ],
    )
