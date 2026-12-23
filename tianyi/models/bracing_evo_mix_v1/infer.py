"""Use BracingEvoMix v1 with EasyNegative and the penultimate CLIP layer."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_embedded_single_file(config, scheduler_class=DDIMScheduler)
    embedding = hf_hub_download(**config["embedding"])
    pipe.load_textual_inversion(embedding, token="EasyNegative")
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, negative_prompt, clip_skip, **sampling):
    device = pipe.device
    positive, _ = pipe.encode_prompt(prompt, device, 1, False, clip_skip=clip_skip)
    negative, _ = pipe.encode_prompt(
        negative_prompt, device, 1, False, clip_skip=clip_skip
    )
    inputs = {
        "prompt_embeds": positive,
        "negative_prompt_embeds": negative,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }
    return pipe(**inputs, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
