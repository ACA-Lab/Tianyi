"""Run DreamShaper’s ComfyUI UNet and VAE on MetaX C500."""

import runpy
import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn.modules.module import register_module_forward_pre_hook

from tianyi.platforms.MUXI_C500._linear import linear_blocks


def project(layer, forward, rows, columns, x):
    if x.dtype != torch.float16 or not x.is_cuda:
        return forward(x)
    if (
        getattr(layer, "comfy_cast_weights", False)
        or getattr(layer, "weight_function", ())
        or getattr(layer, "bias_function", ())
    ):
        from comfy.ops import CastBiasWeightContext

        with CastBiasWeightContext(layer, x, offloadable=True) as (weight, bias):
            return linear_blocks(x, weight, bias, rows=rows, columns=columns)
    return linear_blocks(x, layer.weight, layer.bias, rows=rows, columns=columns)


def configure_unet(module, args):
    if type(module).__name__ != "UNetModel":
        return
    unet_hook.remove()
    for name, layer in module.named_modules():
        if not isinstance(layer, torch.nn.Linear) or layer.bias is None:
            continue
        shape = (layer.in_features, layer.out_features)
        if name == "time_embed.2" or name.endswith(".emb_layers.1"):
            rows, columns = 8, 128
        elif name.endswith(".to_out.0") and shape == (640, 640):
            rows, columns = 3072, 656
        elif name.endswith(".ff.net.2") and shape == (5120, 1280):
            rows, columns = 192, 640
        else:
            continue
        layer.forward = partial(project, layer, layer.forward, rows, columns)


def attention(q, k, v):
    # Keep every key and value when splitting the VAE queries.
    keys = k.flatten(2).contiguous()
    values = v.flatten(2).transpose(1, 2).contiguous()
    blocks = []
    for query in q.flatten(2).transpose(1, 2).split(256, dim=1):
        scores = torch.bmm(query.contiguous(), keys) * (q.size(1) ** -0.5)
        blocks.append(torch.bmm(scores.softmax(dim=-1), values))
    return torch.cat(blocks, dim=1).transpose(1, 2).reshape_as(q).contiguous()


def configure_decoder(module, args):
    if type(module).__name__ == "Decoder":
        decoder_hook.remove()
        module.mid.attn_1.optimized_attention = attention


if __name__ == "__main__":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    decoder_hook = register_module_forward_pre_hook(configure_decoder)
    unet_hook = register_module_forward_pre_hook(configure_unet)
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_path("main.py", run_name="__main__")
