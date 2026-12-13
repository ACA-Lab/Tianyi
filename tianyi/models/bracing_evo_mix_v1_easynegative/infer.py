"""Use BracingEvoMix v1 with EasyNegative and the penultimate CLIP layer."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.sd15_author import conditioning
from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device):
    pipe = load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, device=device
    )
    embedding = hf_hub_download(**config["embedding"])
    pipe.load_textual_inversion(embedding, token="EasyNegative")
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, negative_prompt, clip_skip, **sampling):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    return pipe(**inputs, **sampling).images[0]


def main(device="cuda:0"):
    load = partial(load_pipeline, device=device)
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)


if __name__ == "__main__":
    main()
