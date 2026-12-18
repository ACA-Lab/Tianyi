"""Generate one-step NitroSD-Realism images on MLU590."""

import torch

from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import run


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.nitrofusion_realism import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    return infer.load_pipeline(config, device="cpu").to("mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    height = sampling["height"] // pipe.vae_scale_factor
    width = sampling["width"] // pipe.vae_scale_factor
    channels = pipe.unet.config.in_channels
    noise, _ = normal_noise(seed, channels * height * width)
    latents = torch.from_numpy(noise.astype("float16")).reshape(
        1, channels, height, width
    )
    return generate_image(
        pipe, prompt, seed=seed, latents=latents.to("mlu:0"), **sampling
    )


if __name__ == "__main__":
    run(
        "nitrofusion_realism", __doc__, loader=load_pipeline, generate_image_fn=generate
    )
