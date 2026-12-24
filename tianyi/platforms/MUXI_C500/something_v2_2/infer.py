"""Generate a SomethingV2.2 image with a second pass in latent space."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import hf_hub_download
from torch.nn.functional import interpolate

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import run_cli


class KarrasScheduler(DPMSolverMultistepScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        # The author's preset discards the penultimate sigma.
        super().set_timesteps(num_inference_steps + 1, device=device)
        self.timesteps = self.timesteps[:-1]
        self.sigmas = torch.cat((self.sigmas[:-2], self.sigmas[-1:]))
        self.num_inference_steps = num_inference_steps


def load_model(config):
    scheduler = KarrasScheduler(**config["scheduler"])
    pipe = load_pipeline(config, scheduler=scheduler)
    pipe.load_textual_inversion(
        hf_hub_download(**config["embedding"]), token="EasyNegative"
    )
    return pipe


def conditioning(pipe, prompt, negative_prompt, clip_skip, seed):
    device = pipe.device
    positive, _ = pipe.encode_prompt(prompt, device, 1, False, clip_skip=clip_skip)
    negative, _ = pipe.encode_prompt(
        negative_prompt, device, 1, False, clip_skip=clip_skip
    )
    return {
        "prompt_embeds": positive,
        "negative_prompt_embeds": negative,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    negative_prompt,
    clip_skip,
    hires_scale,
    hires_steps,
    hires_strength,
    **sampling,
):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    latents = pipe(**inputs, **sampling, output_type="latent").images
    size = tuple(round(length * hires_scale) for length in latents.shape[-2:])
    refine = StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=pipe.dtype)
    return refine(
        **inputs,
        image=interpolate(latents, size=size, mode="nearest-exact"),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=round(hires_steps / hires_strength),
    ).images[0]


if __name__ == "__main__":
    run_cli(
        load_model, Path(__file__).with_name("config.json"), __doc__, generate=generate
    )
