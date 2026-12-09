"""Relight an image with Qwen 2511 Lighting Remap on MLU590."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.qwen_lighting_remap.infer import add_color_block
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_lighting_remap"


def prepare_server(work, config):
    headless_server(work, config)
    (work / "custom_nodes").mkdir()
    config["server_args"].extend(("--base-directory", work))


if __name__ == "__main__":
    placements = json.loads((MODEL / "placements.json").read_text())
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="89",
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("94",),
        seed_field="seed",
        save_node="97",
        prepare_image=partial(add_color_block, placements=placements),
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.qwen_lighting_remap.server",
    )
