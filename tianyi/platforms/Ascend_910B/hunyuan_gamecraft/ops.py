"""GameCraft operators for single-device inference."""

import math

import torch


def setup(seed):
    import torch_npu

    torch_npu.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    torch.set_grad_enabled(False)


def posterior(dist, draw):
    return dist.mean + dist.std * draw(dist.mean)


def flash_attn_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k):
    import torch_npu

    if q.shape != k.shape or k.shape != v.shape or cu_q is not cu_k or max_q != max_k:
        raise ValueError("GameCraft expects matching self-attention sequences")

    ends = cu_q.tolist()
    output = []
    for start, end in zip(ends, ends[1:]):
        if end == start:
            continue
        attention = torch_npu.npu_fusion_attention(
            *(tensor[None, start:end].contiguous() for tensor in (q, k, v)),
            q.size(1),
            "BSND",
            scale=1 / math.sqrt(q.size(-1)),
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            sparse_mode=0,
            inner_precise=0,
        )
        output.append(attention[0][0])
    return torch.cat(output)


def pad_volume(x, pads, mode):
    """Replicate boundary slices even when the VAE has only one temporal plane."""
    if mode != "replicate" or x.ndim != 5 or len(pads) != 6 or min(pads) < 0:
        raise ValueError("Expected nonnegative 3D replication padding")
    for dim, left, right in zip((4, 3, 2), pads[::2], pads[1::2]):
        if left or right:
            head = x.narrow(dim, 0, 1)
            tail = x.narrow(dim, x.size(dim) - 1, 1)
            x = torch.cat([head] * left + [x] + [tail] * right, dim=dim)
    return x
