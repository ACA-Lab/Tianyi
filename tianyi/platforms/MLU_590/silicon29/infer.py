"""Generate a Silicon29 image with the author's two-pass sampler."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.functional import interpolate

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_fp16 import separate_convolution_bias

sdpa = F.scaled_dot_product_attention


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
    for name in ("apex", "bitsandbytes", "deepspeed", "xformers", "transformer_engine"):
        sys.modules[name] = None
    from diffusers import DPMSolverMultistepScheduler

    from tianyi.models.stable_diffusion import load_sd15_single_file

    set_precision()
    F.scaled_dot_product_attention = tiled_attention
    pipe = load_sd15_single_file(
        config,
        scheduler_class=DPMSolverMultistepScheduler,
        upcast_vae=False,
        device="mlu:0",
    )
    separate_convolution_bias(pipe.unet)
    return pipe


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
    from diffusers import StableDiffusionImg2ImgPipeline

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
    run_cli(
        load_model, Path(__file__).with_name("config.json"), __doc__, generate=generate
    )
