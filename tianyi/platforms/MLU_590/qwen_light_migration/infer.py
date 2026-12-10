"""Transfer the lighting and tone of a second image on MLU590."""

import json
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_light_migration"


def load_workflow(config):
    config["server_args"].append("--fp8_e4m3fn-unet")
    return config, json.loads((MODEL / "workflow.json").read_text())


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node=("31", "7"),
        load_workflow=load_workflow,
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("14",),
        seed_field="seed",
        save_node="78",
        prepare_adapter=headless_server,
        server_module="tianyi.platforms.MLU_590.qwen_light_migration.server",
    )
