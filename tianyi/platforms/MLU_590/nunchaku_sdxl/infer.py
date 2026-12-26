"""Generate images with Nunchaku SDXL INT4 on one MLU590."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.nunchaku_sdxl.int4 import replace_linears
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    from diffusers import StableDiffusionXLPipeline
    from nunchaku.models.unets.unet_sdxl import NunchakuSDXLUNet2DConditionModel

    weight = hf_hub_download(**config["unet"])
    unet = NunchakuSDXLUNet2DConditionModel.from_pretrained(weight)
    replace_linears(unet)
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    return pipe.to("mlu:0")


def generate(pipe, prompt, *, seed, **sampling):
    size = pipe.vae_scale_factor
    height, width = sampling["height"] // size, sampling["width"] // size
    noise, _ = normal_noise(seed, 4 * height * width)
    latents = torch.from_numpy(noise).bfloat16().reshape(1, 4, height, width)
    return generate_image(
        pipe, prompt, seed=seed, latents=latents.to("mlu:0"), **sampling
    )


if __name__ == "__main__":
    prepare_runtime()
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/nunchaku_sdxl/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
