"""StepLLM attention and BF16 text projections for StepVideo T2V."""

import torch

from tianyi.platforms.MUXI_C500._matmul import matmul


def text_attention(q, k, v, cu_seqlens=None, max_seq_len=None):
    # StepLLM uses a square-root distance penalty with a slope per head.
    with torch.autocast(device_type=q.device.type, enabled=False):
        positions = torch.arange(q.size(1), device=q.device)
        distance = positions[:, None] - positions[None, :]
        slopes = [2 ** (-i / 4) for i in range(1, 33)]
        slopes.extend(2 ** (-i / 8) for i in range(1, 32, 2))
        slope = q.new_tensor(slopes, dtype=torch.float32)[:, None, None]
        bias = -slope * distance.float().clamp_min(0).sqrt()
        dots = q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-2, -1)
        scores = (dots * (q.size(-1) ** -0.5) + bias).masked_fill_(
            distance < 0, -torch.inf
        )
        weights = (scores - scores.amax(-1, keepdim=True)).exp()
        y = weights.bfloat16().float() @ v.transpose(1, 2).float()
        return (
            (y / weights.sum(-1, keepdim=True)).to(v.dtype).transpose(1, 2).contiguous()
        )


def project(layer, inputs, output):
    x = inputs[0].cpu().flatten(0, 1)
    weight = layer.weight.cpu()
    # The output projections round each partial sum before the next tile.
    parts = {(6144, 6144): 2, (6144, 16896): 4}.get(tuple(weight.shape), 1)
    chunks = []
    for rows in weight.split(64):
        total = None
        for a, b in zip(x.chunk(parts, 1), rows.chunk(parts, 1), strict=True):
            product = matmul(a, b.T)
            total = product if total is None else total.bfloat16().float() + product
        chunks.append(total.bfloat16())
    return torch.cat(chunks, 1).reshape_as(output).to(output)


def setup(encoder):
    layers = encoder.text_encoder.transformer.layers
    for block in layers:
        block.attention.core_attention.forward = text_attention
    for block in layers[:3]:
        for name in (
            "attention.wqkv",
            "attention.wo",
            "feed_forward.w1",
            "feed_forward.w2",
        ):
            block.get_submodule(name).register_forward_hook(project)
