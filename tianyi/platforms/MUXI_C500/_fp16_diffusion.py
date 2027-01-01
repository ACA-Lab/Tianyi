"""FP16 spatial convolutions and CLIP attention for MetaX C500 diffusion pipelines."""

from functools import partial
from types import MethodType

import torch
import torch.nn.functional as F


def _conv3x3(layer, x, weight, bias, *, fused_bias):
    """Preserve the model's choice of a fused or separate FP16 bias addition."""
    if x.dtype != torch.float16 or weight.dtype != x.dtype or bias.dtype != x.dtype:
        raise ValueError("Expected FP16 inputs, weights and bias")
    channels = weight.size(0)
    patches = F.unfold(
        x, layer.kernel_size, layer.dilation, layer.padding, layer.stride
    )
    rows = patches.transpose(1, 2).reshape(-1, weight.numel() // channels)
    z = F.linear(rows, weight.flatten(1), bias if fused_bias else None)
    if not fused_bias:
        z = z + bias
    height, width = (
        (x.shape[i + 2] + 2 * layer.padding[i] - 3) // layer.stride[i] + 1
        for i in (0, 1)
    )
    return (
        z.reshape(x.size(0), height, width, channels).permute(0, 3, 1, 2).contiguous()
    )


def use_fp16_convolutions(unet, *, fused_bias):
    for layer in unet.modules():
        if (
            isinstance(layer, torch.nn.Conv2d)
            and layer.kernel_size == (3, 3)
            and layer.groups == 1
            and layer.dilation == (1, 1)
            and layer.padding_mode == "zeros"
            and layer.bias is not None
        ):
            layer._conv_forward = partial(_conv3x3, layer, fused_bias=fused_bias)


def clip_attention(
    self,
    hidden_states,
    attention_mask=None,
    causal_attention_mask=None,
    output_attentions=False,
):
    """CLIP inference using the 4.51 Q scaling and FP16 batched matrix products."""
    if self.training or hidden_states.dtype != torch.float16:
        raise ValueError("Frozen FP16 inference only")
    batch, length, channels = hidden_states.shape
    heads, width = self.num_heads, self.head_dim

    def packed(t):
        return (
            t.reshape(batch, length, heads, width)
            .transpose(1, 2)
            .contiguous()
            .view(batch * heads, length, width)
        )

    query = packed(self.q_proj(hidden_states) * self.scale)
    key = packed(self.k_proj(hidden_states))
    value = packed(self.v_proj(hidden_states))
    scores = torch.bmm(query, key.transpose(1, 2)).view(batch, heads, length, length)
    for mask in (causal_attention_mask, attention_mask):
        if mask is not None:
            assert mask.dtype == scores.dtype
            scores = scores + mask
    weights = torch.softmax(scores.view(batch * heads, length, length), dim=-1)
    assert weights.dtype == value.dtype == torch.float16
    output = torch.bmm(weights, value).view(batch, heads, length, width)
    output = self.out_proj(output.transpose(1, 2).reshape(batch, length, channels))
    return output, (
        weights.view(batch, heads, length, length) if output_attentions else None
    )


def configure_sd21(pipe, attention):
    text = pipe.text_encoder
    text.config._attn_implementation = "eager"
    length = text.config.max_position_embeddings
    mask = torch.full((length, length), torch.finfo(text.dtype).min, dtype=text.dtype)
    mask = mask.triu(1)[None, None].to(text.device)

    def set_mask(module, args, kwargs):
        kwargs["causal_attention_mask"] = mask
        return args, kwargs

    for block in text.text_model.encoder.layers:
        block.self_attn.forward = MethodType(attention, block.self_attn)
        block.self_attn.register_forward_pre_hook(set_mask, with_kwargs=True)
    use_fp16_convolutions(pipe.unet, fused_bias=False)
    return pipe
