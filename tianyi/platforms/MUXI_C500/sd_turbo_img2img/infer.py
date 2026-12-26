"""Edit a source image with SD-Turbo on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion_img2img

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd_turbo_img2img import infer
from tianyi.platforms.MUXI_C500._philox import float32_normal


def draw_noise(draw, offset, shape, *, generator, **kwargs):
    if tuple(shape) != (1, 4, 64, 64) or generator.get_offset() != offset:
        raise RuntimeError("Unexpected SD-Turbo noise shape or RNG offset")
    native = draw(shape, generator=generator, **kwargs)
    if generator.get_offset() != offset + 4:
        raise RuntimeError("Unexpected SD-Turbo RNG advance")
    noise = float32_normal(generator.initial_seed(), offset, shape, fused_rounding=True)
    return torch.from_numpy(noise).to(native)


def generate(pipe, *, prompt, **kwargs):
    pipe.text_encoder.to(device="cpu", dtype=torch.float32)
    tokens = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids
    embeds = pipe.text_encoder(tokens)[0].to(device="cuda:0", dtype=torch.float16)
    pipe.text_encoder.to(device="cuda:0", dtype=torch.float16)

    # Match the accepted posterior and scheduler draws without changing the seed.
    posterior_draw = vae.randn_tensor
    sampler_draw = pipeline_stable_diffusion_img2img.randn_tensor
    vae.randn_tensor = partial(draw_noise, posterior_draw, 0)
    pipeline_stable_diffusion_img2img.randn_tensor = partial(
        draw_noise, sampler_draw, 4
    )
    try:
        return pipe(prompt_embeds=embeds, **kwargs)
    finally:
        vae.randn_tensor = posterior_draw
        pipeline_stable_diffusion_img2img.randn_tensor = sampler_draw


def edit(pipe, request, sampling):
    infer.edit_resized(partial(generate, pipe), request, sampling, size=(512, 512))


if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
