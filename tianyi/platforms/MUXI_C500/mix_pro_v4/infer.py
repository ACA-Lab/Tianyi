"""Generate a two-stage MIX-Pro V4 image with DPM++ 2M Karras."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ModelLoader

from tianyi.models import spandrel_sr
from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.x_mix_v2.pipeline import conditioning


class KarrasScheduler(DPMSolverMultistepScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        # The WebUI preset drops the penultimate sigma on both passes.
        super().set_timesteps(num_inference_steps + 1, device=device)
        self.timesteps = self.timesteps[:-1]
        self.sigmas = torch.cat((self.sigmas[:-2], self.sigmas[-1:]))
        self.num_inference_steps = num_inference_steps


def load_model(config):
    pipe = load_sd15_single_file(
        config, scheduler_class=KarrasScheduler, upcast_vae=False
    )
    checkpoint = hf_hub_download(**config["upscaler"])
    upscaler = ModelLoader().load_from_file(checkpoint).eval().to("cuda:0")
    refine = StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=pipe.dtype)
    return pipe, upscaler, refine


@torch.inference_mode()
def generate(
    model,
    prompt,
    *,
    seed,
    clip_skip,
    negative_prompt,
    weighted_prefix,
    weight,
    upscale,
    hires_steps,
    hires_denoise,
    **sampling,
):
    pipe, upscaler, refine = model
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    negative = inputs["negative_prompt_embeds"]
    length = len(pipe.tokenizer.tokenize(weighted_prefix))
    weights = torch.ones_like(negative[:, :, :1], dtype=torch.float32)
    weights[:, 1 : 1 + length] = weight
    scaled = negative * weights
    inputs["negative_prompt_embeds"] = (scaled * (negative.mean() / scaled.mean())).to(
        negative.dtype
    )

    image = pipe(**inputs, **sampling).images[0]
    size = (image.width * upscale, image.height * upscale)
    enlarged = spandrel_sr.upscale(upscaler, image)
    return refine(
        **inputs,
        image=enlarged.resize(size, Image.Resampling.LANCZOS),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_denoise,
        num_inference_steps=round(hires_steps / hires_denoise),
    ).images[0]


def main():
    run_cli(
        load_model,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
