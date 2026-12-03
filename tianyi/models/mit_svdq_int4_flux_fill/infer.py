"""Edit with MIT HAN Lab's two-file SVDQuant FLUX.1 Fill checkpoint."""

from pathlib import Path

import torch
from diffusers import FluxFillPipeline
from huggingface_hub import snapshot_download
from nunchaku import NunchakuFluxTransformer2dModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.nunchaku_flux_fill.infer import edit


def load_pipeline(config):
    weights = snapshot_download(
        **config["transformer"],
        allow_patterns=[
            "config.json",
            "transformer_blocks.safetensors",
            "unquantized_layers.safetensors",
        ],
    )
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(weights, device="cuda")
    return FluxFillPipeline.from_pretrained(
        config["base"]["repo_id"],
        revision=config["base"]["revision"],
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    ).to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
