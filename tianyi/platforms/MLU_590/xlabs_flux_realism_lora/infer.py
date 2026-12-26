"""Generate images with the XLabs Realism LoRA on MLU590."""

import torch

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.xlabs_ip_adapter import get_noise


def position_embedding(pos, dim, theta):
    from src.flux.math import rope

    # XLabs builds the frequency grid with float64 arange, unavailable on MLU.
    return rope(pos.cpu(), dim, theta).to(pos.device)


if __name__ == "__main__":
    prepare_runtime()
    from src.flux.modules import layers

    from tianyi.models.xlabs_flux_realism_lora.infer import main

    layers.rope = position_embedding
    main(torch.device("mlu:0"), get_noise)
