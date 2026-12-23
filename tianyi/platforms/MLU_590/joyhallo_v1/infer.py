"""Animate a portrait with JoyHallo on one MLU590."""

import math
from types import SimpleNamespace

import torch
import torch_mlu  # noqa: F401
from diffusers.models import attention_processor
from joyhallo.animate import face_animate
from joyhallo.models.motion_module import VersatileAttention

from tianyi.models.joyhallo_v1.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise


def attention(query, key, value, attn_bias=None, op=None, scale=None):
    # Diffusers folds the heads into the batch before calling xFormers.
    if op is not None or query.ndim != 3:
        raise ValueError("Expected flattened JoyHallo attention")
    output = torch.nn.functional.scaled_dot_product_attention(
        query.unsqueeze(1),
        key.unsqueeze(1),
        value.unsqueeze(1),
        attn_mask=None if attn_bias is None else attn_bias.unsqueeze(1),
        scale=scale,
    )
    return output.squeeze(1)


def configure(net):
    offset = 0

    def latents(shape, generator=None, device=None, dtype=None):
        nonlocal offset
        if generator is not None:
            raise ValueError("JoyHallo uses one seed-42 stream across clips")
        noise, offset = normal_noise(42, math.prod(shape), offset)
        return (
            torch.from_numpy(noise.astype("float16"))
            .reshape(shape)
            .to(device=device, dtype=dtype)
        )

    face_animate.randn_tensor = latents
    attention_processor.xformers = SimpleNamespace(
        ops=SimpleNamespace(memory_efficient_attention=attention)
    )
    for unet in (net.reference_unet, net.denoising_unet):
        for layer in unet.modules():
            if isinstance(layer, VersatileAttention):
                layer.set_processor(attention_processor.AttnProcessor())
            elif isinstance(layer, attention_processor.Attention):
                layer.set_processor(attention_processor.XFormersAttnProcessor())


if __name__ == "__main__":
    torch.mlu.set_device(0)
    torch.manual_seed(42)
    main(device="mlu:0", configure=configure)
