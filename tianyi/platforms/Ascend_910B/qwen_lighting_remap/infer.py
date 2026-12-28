"""Relight a reference image with the Qwen Edit 2511 Lighting Remap LoRA."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.qwen_lighting_remap.infer import add_color_block
from tianyi.platforms.Ascend_910B.comfy_quantization import install
from tianyi.platforms.Ascend_910B.comfy_qwen import main

if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[3] / "models/qwen_lighting_remap"
    placements = json.loads((directory / "placements.json").read_text())
    install()
    main(
        "qwen_lighting_remap",
        ("89",),
        "97",
        seed_node="94",
        prepare_image=partial(add_color_block, placements=placements),
        extra_args=("--novram",),
    )
