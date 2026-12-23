"""Generate Diffusion-DPO images with the publisher's SDXL sampling settings."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import download_component, generate_image, run_cli


def load_pipeline(config):
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    directory = download_component(
        config["unet"], "unet", ["config.json", "diffusion_pytorch_model.safetensors"]
    )
    unet = UNet2DConditionModel.from_pretrained(
        directory, torch_dtype=torch.float16, local_files_only=True
    )
    vae = AutoencoderKL.from_pretrained(
        base,
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        add_watermarker=False,
        local_files_only=True,
    ).to("cuda:0")


def generate(pipe, prompt, **kwargs):
    image = generate_image(pipe, prompt, **kwargs)
    return image.resize((512, 512))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
