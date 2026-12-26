"""Run the two DDIM passes from the Gf_style examples."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline
from torch.nn.functional import interpolate

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.sd15_author import conditioning
from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


class UniformDDIM(DDIMScheduler):
    def set_timesteps(self, num_inference_steps, device=None):
        super().set_timesteps(num_inference_steps, device)
        # WebUI's uniform DDIM grid includes step 991 for the 30-step preset.
        total = self.config.num_train_timesteps
        grid = torch.arange(0, total, total // num_inference_steps)
        self.timesteps = (grid.flip(0) + self.config.steps_offset).to(device)


class HiresDDIM(DDIMScheduler):
    def add_noise(self, original_samples, noise, timesteps):
        # WebUI encodes at t_enc and starts decoding one grid point below it.
        stride = self.config.num_train_timesteps // self.num_inference_steps
        return super().add_noise(original_samples, noise, timesteps + stride)


def load_pipeline(config, device):
    vae = Float32Decoder.from_pretrained(
        **config["vae"], torch_dtype=torch.float16, use_safetensors=True
    )
    pipe = load_sd15_single_file(
        config, scheduler_class=UniformDDIM, device=device, upcast_vae=False, vae=vae
    )
    pipe.vae.float()
    pipe.refine = StableDiffusionImg2ImgPipeline.from_pipe(
        pipe,
        vae=pipe.vae,
        scheduler=HiresDDIM.from_config(pipe.scheduler.config),
        torch_dtype=None,
    )
    return pipe


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    negative_prompt,
    clip_skip,
    width,
    height,
    num_inference_steps,
    hires_scale,
    hires_strength,
    **sampling,
):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    latents = pipe(
        **inputs,
        **sampling,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        output_type="latent",
    ).images
    inputs["generator"].manual_seed(seed)
    return pipe.refine(
        **inputs,
        **sampling,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        strength=hires_strength,
        num_inference_steps=int(num_inference_steps / hires_strength),
    ).images[0]


def main(device="cuda:0"):
    load = partial(load_pipeline, device=device)
    run_cli(load, Path(__file__).with_name("config.json"), __doc__, generate=generate)


if __name__ == "__main__":
    main()
