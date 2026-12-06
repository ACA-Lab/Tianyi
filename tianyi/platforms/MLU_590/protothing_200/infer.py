"""Generate images with the ProtoThing 200 ZestyFusion checkpoint on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/protothing_200"


def load_pipeline(config):
    checkpoint = {**config["checkpoint"], "filename": "ZestyFusion_200.safetensors"}
    return load_sd15_single_file(
        {**config, "checkpoint": checkpoint, "scheduler": {}},
        device="mlu:0",
        upcast_vae=False,
    )


if __name__ == "__main__":
    run_cli(load_pipeline, MODEL / "config.json", __doc__)
