"""Generate images with Replicant v2.0."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def generate(pipe, prompt, *, seed, generator_device, negative_prompt, **sampling):
    device = pipe.unet.device
    cpu = torch.device("cpu")
    with torch.inference_mode():
        pipe.text_encoder.to(cpu)
        positive, negative = pipe.encode_prompt(
            prompt, cpu, 1, True, negative_prompt=negative_prompt
        )
        pipe.text_encoder.to(device)
        return pipe(
            prompt_embeds=positive.to(device),
            negative_prompt_embeds=negative.to(device),
            generator=torch.Generator(device=generator_device).manual_seed(seed),
            **sampling,
        ).images[0]


def main(device="cuda:0"):
    run_cli(
        partial(
            load_embedded_single_file,
            scheduler_class=DPMSolverMultistepScheduler,
            device=device,
            upcast_vae=True,
        ),
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
