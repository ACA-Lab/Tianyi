"""Generate a 384p video with Ziyaad30 Pyramid-Flow SD3 on MetaX C500."""

from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from pyramid_dit.mmdit_modules import modeling_mmdit_block
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.pyramid_video import run_cli
from tianyi.models.ziyaad_pyramid_flow_sd3 import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal
from tianyi.platforms.MUXI_C500.ziyaad_pyramid_flow_sd3.projection import (
    install_projection,
)


def masked_attention(query, key, value, **kwargs):
    # The third stage attends to the full history through a boolean mask.
    if query.size(-2) < 2048:
        return F.scaled_dot_product_attention(query, key, value, **kwargs)
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(query, key, value, **kwargs)


class PyramidFlow(infer.JitteredPyramidFlow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for encoder in (
            self.text_encoder.text_encoder,
            self.text_encoder.text_encoder_2,
        ):
            for layer in encoder.text_model.encoder.layers:
                attention = layer.self_attn
                attention.forward = MethodType(CLIPAttention.forward, attention)
        install_projection(self.dit.pos_embed.proj)

    def prepare_latents(self, *args, **kwargs):
        # Preserve the generator offset and perform both initial resizes in FP32.
        native = super().prepare_latents(*args, **kwargs)
        noise = normal(torch.cuda.initial_seed(), native.numel())
        latent = torch.from_numpy(noise).reshape_as(native).bfloat16()
        return latent.float().to(native.device)

    def generate(self, **kwargs):
        modeling_mmdit_block.F = SimpleNamespace(
            pad=F.pad, scaled_dot_product_attention=masked_attention
        )
        try:
            return super().generate(**kwargs)
        finally:
            modeling_mmdit_block.F = F


if __name__ == "__main__":
    # Seed model construction. The shared runner resets the seed for each prompt.
    torch.manual_seed(2342)
    run_cli(Path(infer.__file__).with_name("config.json"), PyramidFlow)
