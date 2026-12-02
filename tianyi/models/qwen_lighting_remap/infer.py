"""Edit an RGB image with the Qwen 2511 Lighting Remap adapter."""

import hashlib
import json
from functools import partial
from pathlib import Path

from PIL import ImageDraw

from tianyi.models.comfy_video import run_image_workflow


def add_color_block(image, request, placements):
    if "rectangle" in request:
        placement = request
    else:
        source = hashlib.sha256(image.tobytes()).hexdigest()
        if source not in placements:
            raise ValueError(
                "Provide color and rectangle in the JSONL request for a new source image."
            )
        placement = placements[source]
    ImageDraw.Draw(image).rectangle(placement["rectangle"], fill=placement["color"])
    return image


if __name__ == "__main__":
    model_dir = Path(__file__).resolve().parent
    placements = json.loads((model_dir / "placements.json").read_text())
    run_image_workflow(
        model_dir,
        __doc__,
        image_node="89",
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("94",),
        seed_field="seed",
        save_node="97",
        prepare_image=partial(add_color_block, placements=placements),
    )
