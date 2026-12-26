"""Generate images with CompVis LDM Text-to-Image Large 256 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler, LDMTextToImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    return LDMTextToImagePipeline.from_pretrained(
        snapshot, torch_dtype=torch.float32, local_files_only=True
    ).to("cuda:0")


def generate(pipe, prompt, *, seed, generator_device, **sampling):
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    # The LDM pipeline passes eta to DDIM but only seeds the initial noise.
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler.step = partial(scheduler.step, generator=generator)
    pipe.scheduler = scheduler
    with torch.inference_mode():
        return pipe(prompt=prompt, generator=generator, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
