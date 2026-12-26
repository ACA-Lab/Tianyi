"""Generate an SDXL image from a depth map with the Zoe T2I-Adapter on C500."""

import json
import math
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.t2i_adapter import pipeline_stable_diffusion_xl_adapter
from diffusers.utils.torch_utils import randn_tensor
from torch.nn import functional as F

from tianyi.models.t2i_adapter_zoe_sdxl import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal
from tianyi.platforms.MUXI_C500.xinsir_scribble_sdxl.infer import unet_conv


def initial_noise(*args, generator, **kwargs):
    # Advance the device generator before reproducing the A100 first draw.
    latent = randn_tensor(*args, generator=generator, **kwargs)
    values = normal(generator.initial_seed(), latent.numel())
    return torch.from_numpy(values).reshape_as(latent).to(latent)


def input_conv(weight, bias, x):
    patches = F.unfold(x.cpu().float(), 3, padding=1)
    result = (weight @ patches).half() + bias
    return result.reshape(len(x), -1, *x.shape[2:]).to(x.device)


def adapter_conv(layer, args, output):
    # Adapter convolutions include the bias before rounding to FP16.
    patches = F.unfold(
        args[0].float(),
        layer.kernel_size,
        dilation=layer.dilation,
        padding=layer.padding,
        stride=layer.stride,
    )
    bias = layer.bias.float() if layer.bias is not None else None
    projected = F.linear(
        patches.transpose(1, 2).contiguous(), layer.weight.float().flatten(1), bias
    )
    output.copy_(projected.transpose(1, 2).reshape_as(output).half())


def spatial_conv(layer, x):
    # The UNet rounds the product before adding its FP16 bias.
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    projected = F.linear(
        patches.transpose(1, 2).contiguous(), layer.weight.float().flatten(1)
    )
    height = (x.shape[2] - 1) // layer.stride[0] + 1
    width = (x.shape[3] - 1) // layer.stride[1] + 1
    result = projected.half() + layer.bias
    return result.transpose(1, 2).reshape(len(x), -1, height, width).contiguous()


def attention(
    native, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
):
    if attn_mask is not None or dropout_p or is_causal:
        return native(q, k, v, attn_mask, dropout_p, is_causal, scale=scale)
    keys = k.float().transpose(-1, -2)
    values = v.float()
    factor = (scale or q.shape[-1] ** -0.5) * math.log2(math.e)
    chunks = []
    for query in q.float().split(1024, dim=-2):
        scores = query @ keys
        weights = torch.exp2((scores - scores.amax(-1, keepdim=True)) * factor)
        chunks.append(((weights / weights.sum(-1, keepdim=True)) @ values).half())
    return torch.cat(chunks, dim=-2)


def unet_forward(forward, *args, **kwargs):
    sdpa = partial(attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", sdpa):
        return forward(*args, **kwargs)


def load_pipeline(config):
    pipe = infer.load_adapter(config)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    for layer in pipe.adapter.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.register_forward_hook(adapter_conv)

    unet = pipe.unet
    unet.forward = partial(unet_forward, unet.forward)
    first = unet.conv_in
    first.forward = partial(
        input_conv,
        first.weight.detach().cpu().float().flatten(1),
        first.bias.detach().cpu().view(1, -1, 1),
    )
    packed = json.loads(Path(__file__).with_name("unet_convolutions.json").read_text())
    for name, layer in unet.named_modules():
        if name in packed:
            layer.forward = partial(unet_conv, layer, **packed[name])
        elif (
            isinstance(layer, torch.nn.Conv2d)
            and layer.kernel_size == (3, 3)
            and layer.bias is not None
            and layer.in_channels >= 8
        ):
            layer.forward = partial(spatial_conv, layer)
    return pipe


if __name__ == "__main__":
    with patch.object(
        pipeline_stable_diffusion_xl_adapter, "randn_tensor", initial_noise
    ):
        infer.run_cli(
            load_pipeline,
            infer.generate,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
