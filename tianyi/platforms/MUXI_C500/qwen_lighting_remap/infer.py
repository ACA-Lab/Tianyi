"""Relight an image with a colored rectangle on MetaX C500."""

import json
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.qwen_lighting_remap import infer as reference

MODEL_DIR = Path(reference.__file__).parent


if __name__ == "__main__":
    placements = json.loads((MODEL_DIR / "placements.json").read_text())
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="89",
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("94",),
        seed_field="seed",
        save_node="97",
        prepare_image=partial(reference.add_color_block, placements=placements),
    )
