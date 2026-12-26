"""Run the archived Wan GGUF workflows in the shared ComfyUI image."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow, run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_workflow(folder, server_args, config):
    config["custom_nodes"] = "/opt/tianyi/comfy-gguf/custom_nodes"
    if server_args is not None:
        config["server_args"] = list(server_args)
    return config, json.loads((folder / "workflow.json").read_text())


def run(model, description, prompt_node="4", *, server_args=None, **options):
    folder = MODELS / model

    run_text_workflow(
        folder,
        prompt_node,
        description,
        load_workflow=partial(load_workflow, folder, server_args),
        prepare_adapter=headless_server,
        **options,
    )


def run_i2v(
    model, description, *, server_args=None, prepare_adapter=headless_server, **options
):
    folder = MODELS / model
    run_image_workflow(
        folder,
        description,
        load_workflow=partial(load_workflow, folder, server_args),
        prepare_adapter=prepare_adapter,
        **options,
    )
