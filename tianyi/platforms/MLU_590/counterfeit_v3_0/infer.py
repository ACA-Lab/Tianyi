"""Run Counterfeit V3.0 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = {
        **config["checkpoint"],
        "filename": "Counterfeit-V3.0.safetensors",
    }
    original_config = hf_hub_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "v1-inference.yaml",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    )
    return load_sd15_single_file(
        {**config, "checkpoint": checkpoint},
        device="mlu:0",
        upcast_vae=False,
        original_config=original_config,
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "counterfeit_v3_0" / "config.json", __doc__)
