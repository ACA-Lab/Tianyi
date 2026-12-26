"""Run the native FLUX.2 image-edit graphs in the shared MLU590 image."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_workflow(config, *, model_dir, gguf):
    config["server_args"].extend(
        ("--disable-cuda-malloc", "--disable-all-custom-nodes")
    )
    if gguf:
        config["server_args"].extend(("--whitelist-custom-nodes", "GGUF"))
        config["custom_nodes"] = "/opt/tianyi/ltx-distilled-gguf/custom_nodes"
    return config, json.loads((model_dir / "workflow.json").read_text())


def run(model, description, *, prompt_node, seed_node, save_node, gguf=False):
    model_dir = MODELS / model
    run_image_workflow(
        model_dir,
        description,
        image_node="76",
        prompt_node=prompt_node,
        seed_nodes=(seed_node,),
        save_node=save_node,
        copy_input=True,
        load_workflow=partial(load_workflow, model_dir=model_dir, gguf=gguf),
        prepare_adapter=headless_server,
    )
