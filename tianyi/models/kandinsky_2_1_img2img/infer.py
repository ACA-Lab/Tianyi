"""Edit images with the frozen Kandinsky 2.1 prior and decoder."""

from pathlib import Path

import torch
from diffusers import (
    KandinskyImg2ImgCombinedPipeline,
    KandinskyImg2ImgPipeline,
    KandinskyPriorPipeline,
)
from diffusers.utils import load_image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, offload_device=None):
    prior = KandinskyPriorPipeline.from_pretrained(
        **config["prior"], torch_dtype=torch.float16
    )
    decoder = KandinskyImg2ImgPipeline.from_pretrained(
        **config["decoder"], torch_dtype=torch.float16
    )
    prior_components = {
        f"prior_{name}": component for name, component in prior.components.items()
    }
    pipe = KandinskyImg2ImgCombinedPipeline(**decoder.components, **prior_components)
    kwargs = {} if offload_device is None else {"device": offload_device}
    pipe.enable_model_cpu_offload(**kwargs)
    return pipe


def edit(pipe, request, sampling):
    image = load_image(str(request["image"]))
    image.thumbnail((768, 768))
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
