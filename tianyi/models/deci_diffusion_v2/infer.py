"""Generate images with DeciDiffusion v2.0."""

import sys
from pathlib import Path

import torch
from diffusers import DDIMScheduler, DiffusionPipeline
from diffusers.configuration_utils import FrozenDict
from diffusers.models.transformers import transformer_2d
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    snapshot = Path(
        snapshot_download(**config["checkpoint"], allow_patterns=config["files"])
    )
    sys.modules.setdefault("diffusers.models.transformer_2d", transformer_2d)
    pipe = DiffusionPipeline.from_pretrained(
        snapshot,
        custom_pipeline=str(snapshot / "pipeline.py"),
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
        safety_checker=None,
        feature_extractor=None,
    )

    # The released constructor replaces the supplied UNet with a fresh FlexibleUNet.
    weights = snapshot / "flexible_unet/diffusion_pytorch_model.safetensors"
    pipe.unet.load_state_dict(load_file(weights), strict=True)
    pipe.unet.to(dtype=torch.float16)
    pipe._internal_dict = FrozenDict(
        {name: value for name, value in pipe.config.items() if name != "image_encoder"}
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
