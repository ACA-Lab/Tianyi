from types import MethodType

import torch
from diffusers.models.attention_processor import AttnProcessor2_0
from torch import nn
from torch.nn import functional as F
from tuneavideo.models.refunet import ReferenceOnlyAttnProc
from tuneavideo.models.transformer_mv2d import XFormersMVAttnProcessor

from tianyi.models.character_gen.views import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import draw_noise


def initial_latents(generator):
    return draw_noise(
        (1, 4, 4, 96, 64),
        generator=generator,
        device=generator.device,
        dtype=torch.float32,
        fused_angle=True,
    )


def causal_mask(module, args, kwargs):
    hidden = args[0] if args else kwargs["hidden_states"]
    size = hidden.shape[1]
    mask = torch.full((size, size), torch.finfo(torch.float16).min, dtype=torch.float16)
    kwargs["causal_attention_mask"] = mask.triu(1)[None, None].to(hidden.device)
    return args, kwargs


def affine(tensor):
    return None if tensor is None else tensor.float()


def layer_norm(layer, input):
    return F.layer_norm(
        input.float(),
        layer.normalized_shape,
        affine(layer.weight),
        affine(layer.bias),
        layer.eps,
    )


def group_norm(layer, input):
    return F.group_norm(
        input.float(),
        layer.num_groups,
        affine(layer.weight),
        affine(layer.bias),
        layer.eps,
    )


def configure(text_encoder, image_encoder, vae, ref_unet, unet):
    text_encoder.config._attn_implementation = "eager"
    for layer in text_encoder.text_model.encoder.layers:
        layer.self_attn.config._attn_implementation = "eager"
        layer.self_attn.register_forward_pre_hook(causal_mask, with_kwargs=True)

    for network in (unet, ref_unet):
        for name, layer in list(network.named_modules()):
            if not hasattr(layer, "processor"):
                continue
            multiview = name.endswith(".attn1")
            processor = XFormersMVAttnProcessor() if multiview else AttnProcessor2_0()
            layer.set_processor(
                ReferenceOnlyAttnProc(
                    processor, enabled=multiview, name=f"{name}.processor"
                )
            )

    # CUDA autocast promotes both the input and the affine parameters to FP32.
    norms = {nn.LayerNorm: layer_norm, nn.GroupNorm: group_norm}
    for network in (text_encoder, image_encoder, vae, ref_unet, unet):
        for layer in network.modules():
            if type(layer) in norms:
                layer.forward = MethodType(norms[type(layer)], layer)


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    main(device="npu", latents=initial_latents, configure=configure)
