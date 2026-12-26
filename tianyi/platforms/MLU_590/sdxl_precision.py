"""Match the SDXL attention and convolution rounding used in the A100 runs."""

from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def clip_attention(
    query, key, value, attn_mask, dropout_p=0.0, is_causal=False, *, scale
):
    if dropout_p or is_causal:
        raise ValueError("Expected CLIP inference with an explicit attention mask.")
    scores = query.float() @ key.float().transpose(-1, -2)
    scores = scores * scale + attn_mask.float()

    # CLIP's 77 keys span two blocks. Rescale the first sum to the joint maximum.
    left, right = scores.split([64, 13], dim=-1)
    first_max = left.amax(-1, keepdim=True)
    first = (left - first_max).exp()
    maximum = torch.maximum(first_max, right.amax(-1, keepdim=True))
    factor = (first_max - maximum).exp()
    second = (right - maximum).exp()
    denominator = first.sum(-1, keepdim=True) * factor + second.sum(-1, keepdim=True)

    # The weights round to FP16 before the FP32 accumulation.
    result = (first.half().float() @ value[:, :, :64].float()) * factor
    result = result + second.half().float() @ value[:, :, 64:].float()
    return (result / denominator).half()


def encode_text(forward, *args, **kwargs):
    with patch.object(F, "scaled_dot_product_attention", clip_attention):
        return forward(*args, **kwargs)


def project(layer, width, value, *, contiguous=True):
    # Round each partial product before reducing the input channels in FP32.
    inputs = value.split(width, dim=-1)
    weights = layer.weight.split(width, dim=-1)
    result = None
    for x, w in zip(inputs, weights, strict=True):
        if contiguous:
            x, w = x.contiguous(), w.contiguous()
        part = F.linear(x, w).float()
        result = part if result is None else result + part
    output = result.half()
    return output if layer.bias is None else output + layer.bias


def convolve(layer, value):
    # The UNet adds the bias after storing the convolution result in FP16.
    output = F.conv2d(
        value,
        layer.weight,
        None,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    )
    return output.add_(layer.bias.view(1, -1, 1, 1))


def apply_unet_and_vae_precision(pipe, *, compensate=False):
    use_centered_group_norm(pipe.unet, compensate=compensate)
    use_centered_group_norm(pipe.vae, compensate=compensate)
    for layer in pipe.unet.modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolve, layer)


def load_pipeline(config, *, upcast_vae=False, compensate=False):
    prepare_runtime()
    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl

    pipe = load_sdxl(config, device="mlu:0", upcast_vae=upcast_vae)
    for encoder in (pipe.text_encoder, pipe.text_encoder_2):
        encoder.forward = partial(encode_text, encoder.forward)
    apply_unet_and_vae_precision(pipe, compensate=compensate)
    return pipe
