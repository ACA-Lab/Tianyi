"""Match the archived FP16 projection and attention rounding for SPO SDXL."""

from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.platforms.MLU_590.group_norm import use_fp16_group_norm
from tianyi.platforms.MLU_590.sdxl_split_k import split_k_linear
from tianyi.platforms.MLU_590.vae_efficient_attention import vae_attention


def _linear(module, original, separate_bias, feed_forward, value):
    result = split_k_linear(module, value, feed_forward=feed_forward)
    if result is not None:
        return result
    if separate_bias and module.bias is not None:
        return F.linear(value, module.weight) + module.bias
    return original(value)


def _convolution(module, value):
    return module._conv_forward(value, module.weight, None) + module.bias.reshape(
        1, -1, 1, 1
    )


def use_spo_precision(pipe):
    from diffusers.models.transformers.transformer_2d import Transformer2DModel

    separate_bias = {
        layer.proj_in
        for layer in pipe.unet.modules()
        if isinstance(layer, Transformer2DModel) and layer.use_linear_projection
    }
    separate_bias.update(
        layer
        for name, layer in pipe.vae.named_modules()
        if name.endswith(("to_q", "to_k", "to_v"))
        and isinstance(layer, torch.nn.Linear)
    )
    for component in (pipe.text_encoder, pipe.text_encoder_2, pipe.unet, pipe.vae):
        for name, module in component.named_modules():
            if isinstance(module, torch.nn.Linear):
                module.forward = partial(
                    _linear,
                    module,
                    module.forward,
                    module in separate_bias,
                    component is pipe.unet and name.endswith(".ff.net.0.proj"),
                )
            if isinstance(module, torch.nn.Conv2d) and module.bias is not None:
                module.forward = partial(_convolution, module)
    use_fp16_group_norm(pipe.unet, dimensions=(3, 4))
    use_fp16_group_norm(pipe.vae, dimensions=(3, 4))


def attention(native, q, k, v, *args, **kwargs):
    if q.shape == k.shape == v.shape == (1, 1, 4096, 512):
        return vae_attention(q, k, v, *args, **kwargs)
    # In the fixed GenEval preset only the denoiser packs two CFG branches.
    backend = (
        SDPBackend.FLASH_ATTENTION
        if q.shape[0] == 2
        else SDPBackend.EFFICIENT_ATTENTION
    )
    with sdpa_kernel(backend):
        return native(q, k, v, *args, **kwargs)
