"""Generate images with Robo Diffusion 2 Base."""

from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler
from transformers import CLIPTextModel

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    repo = checkpoint["repo_id"]
    revision = checkpoint["revision"]
    scheduler = EulerDiscreteScheduler.from_pretrained(
        repo, revision=revision, subfolder="scheduler"
    )
    # Eager CLIP attention keeps later tokens from changing the first token on C500.
    text_encoder = CLIPTextModel.from_pretrained(
        repo,
        revision=revision,
        subfolder="text_encoder",
        torch_dtype=torch.float16,
        use_safetensors=False,
        attn_implementation="eager",
    )
    return load_sd(config, scheduler=scheduler, text_encoder=text_encoder)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        allow_negative_prompt=True,
    )
