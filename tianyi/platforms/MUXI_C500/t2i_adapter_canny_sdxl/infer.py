"""Edit images with the SDXL Canny adapter and native C500 attention."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    StableDiffusionXLAdapterPipeline,
    T2IAdapter,
)

from tianyi.models.image_to_image import run_cli
from tianyi.models.t2i_adapter_canny_sdxl import infer as canny


def load_pipeline(config):
    base, vae = config["base"], config["vae"]
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    adapter = T2IAdapter.from_pretrained(
        config["repo_id"], revision=config["revision"], variant="fp16", **options
    )
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        base["repo_id"], revision=base["revision"], subfolder="scheduler"
    )
    vae = AutoencoderKL.from_pretrained(
        vae["repo_id"], revision=vae["revision"], **options
    )
    return StableDiffusionXLAdapterPipeline.from_pretrained(
        base["repo_id"],
        revision=base["revision"],
        adapter=adapter,
        vae=vae,
        scheduler=scheduler,
        variant="fp16",
        **options,
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        canny.edit,
        Path(canny.__file__).with_name("config.json"),
        __doc__,
    )
