"""Generate images with the Shakker FLUX AntiBlur LoRA."""

from pathlib import Path

import torch

from tianyi.models.diffusion_lora import load_fused_flux
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return load_fused_flux(config, device="cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
