"""Generate images with the MagicalMix v2 Softer preset."""

from pathlib import Path

import torch
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionImg2ImgPipeline,
)
from huggingface_hub import hf_hub_download
from torch.nn import functional as F
from torch.nn.functional import interpolate

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.kontext_attention import chunked_attention
from tianyi.platforms.MUXI_C500.x_mix_v2.pipeline import (
    conditioning,
    load_legacy_weights,
    load_pipeline,
)

CONFIG = Path(__file__).with_name("config.json")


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
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe)(
        **inputs,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=round(hires_steps / hires_strength),
    ).images[0]


def load(config):
    pipe = load_pipeline(config, scheduler_class=EulerAncestralDiscreteScheduler)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    for token, source in config["embeddings"].items():
        source = source.copy()
        sha256 = source.pop("sha256", None)
        if sha256 is not None:
            weights = load_legacy_weights(source, sha256)
            (tensor,) = weights["string_to_param"].values()
            embedding = tensor.contiguous()
        else:
            embedding = hf_hub_download(**source)
        pipe.load_textual_inversion(embedding, token=token)
    return pipe


def main():
    F.scaled_dot_product_attention = chunked_attention
    run_cli(load, CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
