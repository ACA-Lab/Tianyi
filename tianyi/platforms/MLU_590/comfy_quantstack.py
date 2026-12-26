"""Run QuantStack text-to-image workflows in the shared MLU590 image."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_flux_gguf import prepare_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_workflow(config, *, model_dir, vae_source):
    if vae_source is not None:
        config["models"] = [
            vae_source if spec["folder"] == "vae" else spec for spec in config["models"]
        ]
    config["custom_nodes"] = "/opt/tianyi/comfy-gguf/custom_nodes"
    config["server_args"] = [
        "--reserve-vram",
        "4",
        "--disable-cuda-malloc",
        "--async-offload",
        "1",
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes",
        "GGUF",
    ]
    return config, json.loads((model_dir / "workflow.json").read_text())


def run(model, description, *, seed_node, save_node, vae_source=None):
    model_dir = MODELS / model
    run_text_workflow(
        model_dir,
        "4",
        description,
        prepare_adapter=prepare_server,
        load_workflow=partial(
            load_workflow, model_dir=model_dir, vae_source=vae_source
        ),
        seed_nodes=(seed_node,),
        seed_field="seed",
        save_node=save_node,
        output_prefix="image",
    )
