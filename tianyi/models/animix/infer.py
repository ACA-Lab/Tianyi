"""Generate images with the AniMix checkpoint."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.sd15_author import conditioning, load_pipeline
from tianyi.models.text_to_image import run_cli


@torch.inference_mode()
def generate(pipe, prompt, *, seed, negative_prompt, clip_skip, **sampling):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    return pipe(**inputs, **sampling).images[0]


def main(device="cuda:0"):
    load = partial(
        load_pipeline, scheduler_class=DPMSolverMultistepScheduler, device=device
    )
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)


if __name__ == "__main__":
    main()
