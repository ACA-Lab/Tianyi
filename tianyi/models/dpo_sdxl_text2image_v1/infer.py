"""Generate images with the Diffusion-DPO SDXL UNet."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import download_component, generate_image, run_cli


def load_pipeline(config, device="cuda:0"):
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    directory = download_component(
        config["unet"], "unet", ["config.json", "diffusion_pytorch_model.safetensors"]
    )
    unet = UNet2DConditionModel.from_pretrained(
        directory, torch_dtype=torch.float16, local_files_only=True
    )
    # The original base contained full-precision CLIP weights and the FP16 VAE variant.
    vae = Float32Decoder.from_pretrained(
        base,
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        add_watermarker=False,
    )
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe.to(device)


def generate(pipe, prompt, **sampling):
    image = generate_image(pipe, prompt, **sampling)
    return image.resize((512, 512))


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
