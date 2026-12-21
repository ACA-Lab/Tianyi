"""Generate images with Ideogram 4 NF4 on MetaX C500."""

import math
from pathlib import Path

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from ideogram4.modeling_ideogram4 import Ideogram4Attention

from tianyi.models.ideogram4_native import run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(*shape, generator, device, dtype):
    offset = generator.get_offset()
    noise = normal(
        generator.initial_seed(),
        math.prod(shape),
        start_offset=offset,
        positive_zero=True,
    )
    generator.set_offset(offset + 4)
    return torch.from_numpy(noise.reshape(shape)).to(device=device, dtype=dtype)


def nf4_linear(x, weight, quant_state, bias=None):
    # Scale the two NF4 codes in each byte before rounding to BF16.
    packed = weight.t().contiguous().view(torch.uint8).flatten()
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).flatten().long()
    blocks = torch.arange(codes.numel(), device=x.device) // quant_state.blocksize
    codebook = quant_state.code.float().to(x.device)
    scales = quant_state.absmax.to(x.device)
    values = codebook[codes] * scales[blocks]
    return F.linear(x, values.reshape(quant_state.shape).to(x.dtype), bias)


def attention(q, k, v, attn_mask):
    output = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=attn_mask
    )
    return output.to(q.dtype)


def configure(pipe, config, sampling):
    pipe.randn = initial_noise
    for model in (pipe.conditional_transformer, pipe.unconditional_transformer):
        for layer in model.modules():
            if isinstance(layer, Ideogram4Attention):
                layer.attention = attention


if __name__ == "__main__":
    bnb.matmul_4bit = nf4_linear
    model = Path(__file__).resolve().parents[3] / "models/ideogram_4_nf4"
    run_cli(model / "config.json", __doc__, configure)
