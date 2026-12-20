"""Match the BF16 reductions of Klein Base 4B's Qwen3 text encoder."""

import math

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp2, rsqrt
from tianyi.platforms.MLU_590.t5_bf16 import batch_matmul, matmul


def rms_norm(x, layer):
    width = x.size(-1)
    squares = x.float().square()
    if width == 128:
        # Q and K sum values 32 elements apart before the pairwise reduction.
        lanes = sum(squares.unflatten(-1, (4, 32)).unbind(-2))
    else:
        groups = squares.unflatten(-1, (-1, 32, 4))
        total = sum(groups.unbind(-3))
        lanes = sum(total.unbind(-1))
    while lanes.size(-1) > 1:
        lanes = lanes[..., ::2] + lanes[..., 1::2]
    scale = rsqrt(lanes * (1 / width) + 1e-6)
    return (x.float() * scale).bfloat16() * layer.weight.detach().cpu()


def linear(x, layer):
    return matmul(x, layer.weight.detach().cpu().T).bfloat16()


def rotate(x, layer, cos, sin):
    x = rms_norm(x, layer)
    left, right = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-right, left), dim=-1) * sin).transpose(0, 1)


def attention_sum(values):
    # The short-context kernel reduces four 32-token tiles in four lanes.
    tiles = F.pad(values, (0, 128 - values.size(-1))).unflatten(-1, (4, 4, 4, 2))
    first, *rest = tiles.unbind(-3)
    lanes = first[..., 0] + first[..., 1]
    for pair in rest:
        lanes = lanes + pair[..., 0] + pair[..., 1]
    a, b, c, d = lanes.unbind(-1)
    return sum(((a + b) + (c + d)).unbind(-1)).unsqueeze(-1)


def attention(x, layer, mask):
    steps = torch.arange(512).float()
    freq = 1 / (1e6 ** (torch.arange(0, 128, 2).float() / 128))
    angles = (steps[:, None] * freq).repeat(1, 2)
    cos = angles.cos().bfloat16()[:, None, :]
    sin = angles.sin().bfloat16()[:, None, :]
    q, k, v = [
        linear(x, projection).reshape(512, -1, 128)
        for projection in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    q = rotate(q, layer.q_norm, cos, sin)
    k = rotate(k, layer.k_norm, cos, sin).repeat_interleave(4, dim=0)
    v = v.transpose(0, 1).repeat_interleave(4, dim=0)
    length = mask.size(-1)
    logits = batch_matmul(q, k[:, :length].transpose(1, 2))
    logits.masked_fill_(~mask, -torch.inf)
    # Convert to base two after scaling the heads. Combining the factors changes rounding.
    scaled = (logits * (128**-0.5)) * math.log2(math.e)
    weights = exp2(scaled - scaled.amax(-1, keepdim=True))
    values = batch_matmul(weights.bfloat16(), v[:, :length])
    context = (values * attention_sum(weights).reciprocal()).bfloat16()
    return linear(context.transpose(0, 1).reshape(512, -1), layer.o_proj)


def encode_layer(x, layer, mask):
    residual = x + attention(rms_norm(x, layer.input_layernorm), layer.self_attn, mask)
    x = rms_norm(residual, layer.post_attention_layernorm)
    mlp = layer.mlp
    hidden = F.silu(linear(x, mlp.gate_proj)) * linear(x, mlp.up_proj)
    # The down projection rounds the first 4864 channels before adding the rest.
    left, right = hidden.chunk(2, dim=-1)
    a, b = mlp.down_proj.weight.detach().cpu().chunk(2, dim=-1)
    first = matmul(left, a.T).bfloat16()
    return residual + (first.float() + matmul(right, b.T)).bfloat16()


def use_bf16_reductions(encoder):
    mask = None

    def prepare(module, args, kwargs):
        nonlocal mask
        valid = kwargs["attention_mask"].cpu().bool()
        length = int(valid.sum())
        if not 0 < length <= 128 or not torch.equal(
            valid, (torch.arange(512) < length).unsqueeze(0)
        ):
            raise ValueError("Klein ERP expects 1 to 128 tokens with right padding")
        columns = torch.arange((length + 7) // 8 * 8)
        mask = (columns < length) & (columns <= torch.arange(512)[:, None])

    def apply(layer, args, kwargs, output):
        x = args[0] if args else kwargs["hidden_states"]
        with torch.device("cpu"):
            hidden = encode_layer(x[0].detach().cpu(), layer, mask)
        hidden = hidden.unsqueeze(0).to(x.device)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    encoder.register_forward_pre_hook(prepare, with_kwargs=True)
    for layer in encoder.model.layers[:27]:
        layer.register_forward_hook(apply, with_kwargs=True)
