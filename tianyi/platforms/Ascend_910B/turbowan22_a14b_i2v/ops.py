"""INT8 projections and sparse attention for the TurboWan noise experts."""

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn


class FP32Linear(nn.Linear):
    """Keep the stored BF16 parameters outside the sampler's FP32 projections."""

    def forward(self, x):
        return F.linear(x, self.weight.float(), self.bias.float())


def quantize(x):
    rows, width = x.shape
    blocks = F.pad(x, (0, 0, 0, -rows % 128)).float().view(-1, 128, width // 128, 128)
    peak = blocks.abs().amax(dim=(1, 3)).clamp_min_(1e-8)
    values = blocks * (128 / peak)[:, None, :, None]
    return values.round_().clamp_(-128, 127).to(torch.int8).view(-1, width), peak / 128


class Int8Linear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        out_dim, in_dim = layer.weight.shape
        self.register_buffer(
            "int8_weight", torch.empty_like(layer.weight, dtype=torch.int8)
        )
        self.register_buffer(
            "scale", torch.empty(out_dim // 128, in_dim // 128, dtype=torch.float32)
        )
        self.register_buffer("bias", torch.empty_like(layer.bias))

    def forward(self, x):
        out_dim, in_dim = self.int8_weight.shape
        inputs = x.reshape(-1, in_dim)
        output = x.new_empty(len(inputs), out_dim)
        ones = torch.ones(out_dim, device=x.device, dtype=torch.float32)
        for start in range(0, len(inputs), 8192):
            chunk = inputs[start : start + 8192]
            values, scales = quantize(chunk)
            acc = torch.zeros(
                len(values) // 128,
                128,
                out_dim // 128,
                128,
                device=x.device,
                dtype=torch.float32,
            )
            # Each set of 128 input channels has its own pair of scales.
            for i in range(in_dim // 128):
                cols = slice(i * 128, (i + 1) * 128)
                a = values[:, cols].contiguous()
                b = self.int8_weight[:, cols].contiguous()
                product = torch_npu.npu_quant_matmul(
                    a, b.T, ones, output_dtype=torch.int32
                )
                scale = scales[:, i, None] * self.scale[None, :, i]
                acc.addcmul_(product.float().view_as(acc), scale[:, None, :, None])
            output[start : start + len(chunk)] = acc.view(-1, out_dim)[: len(chunk)].to(
                x.dtype
            )
        return output.view(*x.shape[:-1], out_dim) + self.bias


def block_means(x, size):
    batch, heads, length, dim = x.shape
    padded = F.pad(x, (0, 0, 0, -length % size))
    sums = padded.view(batch, heads, -1, size, dim).float().sum(3)
    starts = torch.arange(sums.size(2), device=x.device) * size
    counts = (length - starts).clamp_max(size)
    return (sums / counts[None, None, :, None].float()).to(x.dtype)


def select_blocks(q, k, fraction, query_size, key_size):
    queries = block_means(q, query_size)
    keys = block_means(k - k.mean(dim=-2, keepdim=True), key_size)
    scores = queries @ keys.transpose(-1, -2)
    count = int(fraction * scores.size(-1))
    return torch.topk(scores, count, dim=-1, sorted=False).indices


def sparse_attention(q, k, v, selected, query_size, key_size):
    batch, heads, length, dim = q.shape
    queries = F.pad(q, (0, 0, 0, -length % query_size)).view(-1, 1, query_size, dim)
    keys = F.pad(k, (0, 0, 0, -length % key_size)).view(-1, key_size, dim)
    values = F.pad(v, (0, 0, 0, -length % key_size)).view_as(keys)
    blocks_per_head = keys.size(0) // (batch * heads)
    offsets = (
        torch.arange(batch * heads, device=q.device).view(batch, heads, 1, 1)
        * blocks_per_head
    )
    local = selected.reshape(-1, selected.size(-1))
    indices = (selected + offsets).reshape_as(local)
    positions = torch.arange(key_size, device=q.device)
    output = torch.empty_like(queries)

    # Gather only the selected keys for 128 query blocks at a time.
    for start in range(0, len(queries), 128):
        span = slice(start, start + 128)
        rows = indices[span].flatten()
        shape = (len(queries[span]), 1, -1, dim)
        mask = None
        if length % key_size:
            valid = local[span, :, None] * key_size + positions < length
            mask = valid.view(shape[0], 1, 1, -1)
        output[span] = F.scaled_dot_product_attention(
            queries[span],
            keys.index_select(0, rows).view(shape),
            values.index_select(0, rows).view(shape),
            attn_mask=mask,
        )
    return output.view(batch, heads, -1, dim)[:, :, :length].contiguous()


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_attn = None

    def forward(self, q, k, v):
        if self.local_attn is not None:
            return self.local_attn(q, k, v).flatten(2)
        queries = q.transpose(1, 2).split(4096, dim=2)
        keys = k.transpose(1, 2)
        values = v.transpose(1, 2)
        chunks = [
            F.scaled_dot_product_attention(part, keys, values) for part in queries
        ]
        return torch.cat(chunks, dim=2).transpose(1, 2).flatten(2)
