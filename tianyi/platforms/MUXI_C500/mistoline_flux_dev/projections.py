"""BF16 projections for the Misto ControlNet and FLUX denoiser."""

from collections import Counter

import torch
import torch.nn.functional as F
from einops import rearrange

from tianyi.platforms.MUXI_C500._matmul import matmul

_cache = {}
_calls = Counter()


def reset():
    _cache.clear()
    _calls.clear()


def linear(layer, x):
    result = matmul(x[0], layer.weight.T) + layer.bias.detach().cpu().float()
    return result.bfloat16().unsqueeze(0)


def project(layer, x):
    # Positive and negative passes share the image and reuse their text each step.
    inputs = x.detach().cpu()
    entries = _cache.setdefault(layer, [])
    for previous, output in entries:
        if torch.equal(inputs, previous):
            return output.to(x.device)
    output = linear(layer, inputs)
    if len(entries) == 2:
        entries.pop(0)
    entries.append((inputs.clone(), output))
    return output.to(x.device)


def conv(layer, x):
    stride = layer.stride[0]
    padding = layer.padding[0]
    size = layer.kernel_size[0]
    tiles = F.pad(x, (padding,) * 4).unfold(2, size, stride).unfold(3, size, stride)
    height, width = tiles.shape[2:4]

    def pack(values, rows):
        # Each spatial position starts on a group of eight channels.
        return F.pad(values, (0, -values.size(-1) % 8)).reshape(rows, -1)

    inputs = pack(tiles.permute(0, 2, 3, 4, 5, 1).contiguous(), height * width)
    weight = layer.weight.detach().cpu().permute(0, 2, 3, 1).contiguous()
    result = matmul(inputs, pack(weight, 16).T).bfloat16() + layer.bias.detach().cpu()
    return result.view(1, height, width, 16).permute(0, 3, 1, 2).contiguous()


def condition(net, edges):
    if net not in _cache:
        x = edges.detach().cpu().contiguous()
        for layer in net.input_cond_block.encoder:
            x = F.silu(x) if isinstance(layer, torch.nn.SiLU) else conv(layer, x)
        tokens = rearrange(x, "b c (h p) (w q) -> b (h w) (c p q)", p=2, q=2)
        _cache[net] = linear(net.pos_embed_input, tokens).to(edges.device)
    return _cache[net]


def first_block(block, **kwargs):
    # Apply the QKV correction to both guidance passes of the first step.
    _calls[block] += 1
    if _calls[block] > 2:
        return block(**kwargs)

    def project_qkv(layer, args, output):
        return linear(layer, args[0]).to(output.device)

    hook = block.img_attn.qkv.register_forward_hook(project_qkv)
    try:
        return block(**kwargs)
    finally:
        hook.remove()


def control_attention(q, k, v):
    with torch.autocast(device_type=q.device.type, enabled=False):
        keys = k.float().transpose(-2, -1)
        values = v.float()
        output = torch.empty_like(q)
        scale = q.size(-1) ** -0.5
        for start in range(0, q.size(2), 512):
            tile = slice(start, start + 512)
            scores = (q[:, :, tile].float() @ keys) * scale
            output[:, :, tile] = (scores.softmax(dim=-1) @ values).to(q.dtype)
        return output
