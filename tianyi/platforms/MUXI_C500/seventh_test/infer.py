"""Generate images with 7th Test on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_sd(config, upcast_vae=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        solver_order=2,
        use_karras_sigmas=True,
    )
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, negative_prompt, **sampling):
    text = ", ".join(negative_prompt) + ","
    positive, negative = pipe.encode_prompt(
        prompt, pipe.device, 1, True, negative_prompt=text
    )
    # Only the phrases carry weights. Leave the commas and special tokens unchanged.
    weights = torch.ones_like(negative[:, :, :1])
    start = 1
    for phrase, weight in negative_prompt.items():
        end = start + len(pipe.tokenizer.tokenize(phrase))
        weights[:, start:end] = weight
        start = end + 1
    weighted = negative * weights
    weighted *= negative.mean() / weighted.mean()
    return pipe(
        prompt_embeds=positive,
        negative_prompt_embeds=weighted,
        generator=torch.Generator(device=generator_device).manual_seed(seed),
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
