"""Generate images with ResAdapter v1 on Stable Diffusion XL."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.sdxl_base import download_base
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    adapter = config["adapter"]
    lora = Path(hf_hub_download(**adapter, filename="pytorch_lora_weights.safetensors"))
    normalization = hf_hub_download(
        **adapter, filename="diffusion_pytorch_model.safetensors"
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        download_base(), torch_dtype=torch.float16, local_files_only=True
    )
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name)
    _, unexpected = pipe.unet.load_state_dict(load_file(normalization), strict=False)
    if unexpected:
        raise ValueError(f"ResAdapter normalization keys missing in SDXL: {unexpected}")
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
