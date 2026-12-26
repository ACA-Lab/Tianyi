import torch
from transformers.activations import GELUActivation, QuickGELUActivation

from tianyi.models.diffusion_lora import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main


def quick_gelu(x):
    product = (x.float() * 1.702).to(x.dtype)
    return x * torch.sigmoid(product.float()).to(x.dtype)


def gelu(x):
    z = x.float()
    return (0.5 * z * (1 + torch.erf(z * 0.7071067811865476))).to(x.dtype)


def load_stickers(config, device):
    pipe = load_pipeline(config, device=device)
    for layer in pipe.text_encoder.modules():
        if isinstance(layer, QuickGELUActivation):
            layer.forward = quick_gelu
    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, GELUActivation):
            layer.forward = gelu
    return pipe


if __name__ == "__main__":
    with fp32_attention():
        main("stickers_redmond", load_stickers)
