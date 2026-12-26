"""Enhance low-light RGB images at their native resolution."""

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name, load, enhance):
    def load_pipeline(config):
        use_fp32()
        snapshot = dict(config["snapshot"])
        if "keras_metadata.pb" not in snapshot["allow_patterns"]:
            snapshot["allow_patterns"] = [
                *snapshot["allow_patterns"],
                "keras_metadata.pb",
            ]
        return load(Path(snapshot_download(**snapshot)))

    @torch.inference_mode()
    def edit(model, request, sampling):
        with Image.open(request["image"]) as source:
            pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        image = enhance(pixels, model)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)

    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(load_pipeline, edit, config, __doc__, prompt_required=False)
