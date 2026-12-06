"""Run the archived Wan GGUF workflows in the shared ComfyUI image."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def run(model, description, prompt_node="4", *, server_args=(), **options):
    folder = Path(__file__).resolve().parents[2] / "models" / model

    def load_workflow(config):
        config["custom_nodes"] = "/opt/tianyi/comfy-gguf/custom_nodes"
        config["server_args"].extend(server_args)
        return config, json.loads((folder / "workflow.json").read_text())

    run_text_workflow(
        folder,
        prompt_node,
        description,
        load_workflow=load_workflow,
        prepare_adapter=headless_server,
        **options,
    )
