"""Generate images with the CUDA SDXL base linked by Apple's Core ML release."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = download_files(**config["checkpoint"])
    return StableDiffusionXLPipeline.from_pretrained(
        checkpoint,
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        add_watermarker=True,
        local_files_only=True,
    ).to(device)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
