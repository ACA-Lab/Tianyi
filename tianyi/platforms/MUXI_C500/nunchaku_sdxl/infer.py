"""Generate images with the Nunchaku rank-32 INT4 SDXL UNet on MetaX C500."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_sdxl.unet import load_unet

CONFIG = Path(__file__).resolve().parents[3] / "models/nunchaku_sdxl/config.json"


def load_pipeline(config):
    unet = load_unet(hf_hub_download(**config["unet"]))
    base = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        unet=unet,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    run_cli(load_pipeline, CONFIG, __doc__)
