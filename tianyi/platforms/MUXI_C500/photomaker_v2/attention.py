"""SDXL and PhotoMaker encoder attention for C500."""

from functools import partial
from unittest.mock import patch

import torch
from diffusers.models.attention import GEGLU
from torch.nn import functional as F

from .operators import attend, project, tables


def encoder_attention(
    layer,
    vision,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    if attention_mask is not None or output_attentions:
        raise ValueError("PhotoMaker uses unpadded attention without returning weights")
    q, k, v = [
        op(hidden_states).view(1, hidden_states.size(1), -1, 64).transpose(1, 2)
        for op in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    y = attend(q, k, v, causal=not vision, vision=vision)
    return layer.out_proj(y.transpose(1, 2).reshape_as(hidden_states)), None


def patch_embedding(layer, x):
    patches = F.unfold(x.float(), 14, stride=14).transpose(1, 2).reshape(256, 588)
    weights = layer.weight.float().reshape(1024, 588)
    out = x.new_zeros((256, 1024), dtype=torch.float32)
    for col, weight in zip(patches.T, weights.T):
        out = torch.addcmul(out, col[:, None], weight)
    return out.half().T.reshape(1, 1024, 16, 16)


def batched(left, right):
    pad = (-left.size(-1) % 16, 0)
    return torch.stack(
        [project(F.pad(x, pad), F.pad(y, pad)) for x, y in zip(left, right)]
    ).half()


def perceiver(module, x, latents):
    a, b = module.norm1(x), module.norm2(latents)
    q = module.to_q(b)
    k, v = module.to_kv(torch.cat((a, b), dim=-2)).chunk(2, dim=-1)
    q, k, v = [t.reshape(-1, 16, 128).transpose(0, 1) for t in (q, k, v)]
    logits = batched(q * 128**-0.25, k * 128**-0.25)
    probabilities = logits.float().softmax(-1).half()
    z = batched(probabilities, v.transpose(1, 2)).transpose(0, 1).reshape(1, 2, -1)
    return module.to_out(z)


def unet_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        attn_mask is not None
        or dropout_p
        or is_causal
        or scale not in (None, 0.125)
        or enable_gqa
    ):
        raise ValueError("Unexpected SDXL attention settings")
    return attend(query, key, value)


def activation(name):
    lut = tables()[name].cuda()

    def apply(x):
        if name == "silu32" and x.dtype != torch.float16:
            return F.silu(x)
        return lut[x.view(torch.int16).long() & 65535]

    return apply


def outer(layer, entry, x):
    y = project(x, layer.weight)
    return y.half() + layer.bias if entry else (y + layer.bias.float()).half()


def install(pipe):
    gelu, quick, silu = [activation(name) for name in ("gelu16", "quick", "silu32")]
    model = pipe.id_encoder
    conv = model.vision_model.embeddings.patch_embedding
    conv.forward = partial(patch_embedding, conv)
    for enc, fn in [
        (model.vision_model, quick),
        (pipe.text_encoder.text_model, quick),
        (pipe.text_encoder_2.text_model, gelu),
    ]:
        for layer in enc.encoder.layers:
            att = layer.self_attn
            att.forward = partial(encoder_attention, att, enc is model.vision_model)
            layer.mlp.activation_fn.forward = fn
    for att, _ in model.qformer_perceiver.perceiver_resampler.layers:
        att.forward = partial(perceiver, att)
    for module in model.modules():
        if type(module) is torch.nn.GELU:
            module.forward = gelu

    for name, layer in pipe.unet.named_modules():
        if name.endswith((".proj_in", ".proj_out")) and ".attentions." in name:
            op = getattr(layer, "base_layer", layer)
            op.forward = partial(outer, op, name.endswith(".proj_in"))
        if isinstance(layer, GEGLU):
            layer.gelu = gelu
        if type(layer) is torch.nn.SiLU:
            layer.forward = silu
    pipe.unet.forward = patch.object(F, "scaled_dot_product_attention", unet_attention)(
        pipe.unet.forward
    )
