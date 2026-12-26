"""Run the two DDIM passes from the Gf_style examples."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from torch.nn.functional import interpolate

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import _load_embedded_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.x_mix_v2.pipeline import conditioning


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


def channels_last(module, inputs):
    latents, *args = inputs
    return latents.contiguous(memory_format=torch.channels_last), *args


def load_pipeline(config):
    vae = Float32Decoder.from_pretrained(
        **config["vae"], torch_dtype=torch.float16, use_safetensors=True
    )
    base = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/*.json",
            "tokenizer/*",
            "feature_extractor/*.json",
        ],
    )
    scheduler = UniformDDIM.from_pretrained(base, subfolder="scheduler")
    pipe = _load_embedded_pipeline(
        hf_hub_download(**config["checkpoint"]),
        base,
        scheduler,
        upcast_vae=False,
        vae=vae,
    )
    pipe.vae.float()
    pipe.refine = StableDiffusionImg2ImgPipeline.from_pipe(
        pipe,
        vae=pipe.vae,
        scheduler=HiresDDIM.from_config(pipe.scheduler.config),
        torch_dtype=None,
    )
    # Both DDIM passes share this UNet.
    torch.nn.utils.convert_conv2d_weight_memory_format(pipe.unet, torch.channels_last)
    pipe.unet.register_forward_pre_hook(channels_last)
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


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
