"""Run Chroma1 Flash with T5 on the second MLU590."""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def t5_projection(layer, x):
    # Match the A100 FP16 accumulator rounding after each 1,024 input channels.
    total = None
    for start in range(0, x.shape[-1], 1024):
        cols = slice(start, start + 1024)
        part = F.linear(x[..., cols].float(), layer.weight[:, cols].float())
        total = (part if total is None else total.float() + part).to(x.dtype)
    return total


def guidance_norm(layer, x):
    # PyTorch 2.6 takes the default epsilon from the input dtype.
    value = x.float()
    variance = value.square().mean(dim=-1, keepdim=True)
    scale = torch.rsqrt(variance + torch.finfo(x.dtype).eps)
    return (value * scale).to(x.dtype) * layer.weight


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux_multi_gpu import load_chroma_pipeline

    torch.set_num_threads(6)
    pipe = load_chroma_pipeline(config, device="mlu")
    for block in pipe.text_encoder.encoder.block:
        attention = block.layer[0].SelfAttention
        for layer in (attention.q, attention.k, attention.v, attention.o):
            layer.forward = MethodType(t5_projection, layer)
    for norm in pipe.transformer.distilled_guidance_layer.norms:
        norm.forward = MethodType(guidance_norm, norm)
    return pipe


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/chroma1_flash"
    run_cli(load_pipeline, model / "config.json", __doc__)
