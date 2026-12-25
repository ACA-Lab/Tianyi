"""Generate images with two Silicon29 denoising passes on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from torch.nn import functional as F
from torch.nn.functional import interpolate
from torch.nn.functional import scaled_dot_product_attention as sdpa

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def tiled_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if query.size(-2) <= 2048 or attn_mask is not None or dropout_p or is_causal:
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)
    # Each query block attends to the full sequence at 1024 pixels.
    return torch.cat(
        [sdpa(q.contiguous(), key, value, **kwargs) for q in query.split(2048, dim=-2)],
        dim=-2,
    )


def load_model(config):
    return load_sd15_single_file(
        config, scheduler_class=DPMSolverMultistepScheduler, upcast_vae=False
    )


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    generator_device,
    negative_prompt,
    guidance_scale,
    hires_scale,
    hires_steps,
    hires_strength,
    **sampling,
):
    inputs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "guidance_scale": guidance_scale,
        "generator": torch.Generator(generator_device).manual_seed(seed),
    }
    latents = pipe(**inputs, **sampling, output_type="latent").images
    # Antialiased bicubic interpolation needs FP32 on the CPU.
    enlarged = interpolate(
        latents.float().cpu(), scale_factor=hires_scale, mode="bicubic", antialias=True
    )
    refine = StableDiffusionImg2ImgPipeline.from_pipe(pipe, torch_dtype=latents.dtype)
    return refine(
        **inputs,
        image=enlarged.to(latents),
        num_inference_steps=round(hires_steps / hires_strength),
        strength=hires_strength,
    ).images[0]


if __name__ == "__main__":
    with patch.object(F, "scaled_dot_product_attention", tiled_attention):
        run_cli(
            load_model,
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
