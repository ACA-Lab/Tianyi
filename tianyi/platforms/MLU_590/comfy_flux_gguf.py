"""Use the native ComfyUI GGUF workflow for FLUX Dev on MLU590."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def prepare_server(work, config):
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))
    headless_server(work, config)


def load_workflow(config, *, model_dir, reserve_vram):
    for spec in config["models"]:
        if spec["folder"] == "vae":
            spec.update(
                repo_id="AI-ModelScope/FLUX.1-dev",
                modelscope_revision="a23b462e3c4e0923fa80e4a077d0f60c42825316",
                sha256="afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
            )
            spec.pop("revision")
    config["custom_nodes"] = "/opt/tianyi/comfy-gguf/custom_nodes"
    config["server_args"] = [
        "--reserve-vram",
        str(reserve_vram),
        "--highvram",
        "--disable-async-offload",
    ]
    return config, json.loads((model_dir / "workflow.json").read_text())


def run(model, description, *, seed_node, save_node, reserve_vram):
    model_dir = MODELS / model
    run_text_workflow(
        model_dir,
        "4",
        description,
        prepare_adapter=prepare_server,
        load_workflow=partial(
            load_workflow, model_dir=model_dir, reserve_vram=reserve_vram
        ),
        seed_nodes=(seed_node,),
        seed_field="seed",
        save_node=save_node,
        output_prefix="image",
    )
