"""Run the four Ulysses sequence shards in order on one C500."""

import torch
from flash_attn import flash_attn_func


def exchange(chunks, source, target):
    stripes = [chunk.chunk(4, dim=source) for chunk in chunks]
    return [torch.cat(group, dim=target) for group in zip(*stripes)]


def attention(layer, tokens, grid, frequencies, rotate):
    # Gather the full sequence for one quarter of the heads at a time.
    queries, keys, values = [], [], []
    for index, token in enumerate(tokens):
        shape = (*token.shape[:2], layer.num_heads, layer.head_dim)
        offset = index * token.size(1)
        query = layer.norm_q(layer.q(token)).view(shape)
        key = layer.norm_k(layer.k(token)).view(shape)
        queries.append(rotate(query, grid, frequencies, offset).bfloat16())
        keys.append(rotate(key, grid, frequencies, offset).bfloat16())
        values.append(layer.v(token).view(shape))

    heads = [
        flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
        for q, k, v in zip(
            exchange(queries, 2, 1), exchange(keys, 2, 1), exchange(values, 2, 1)
        )
    ]
    return exchange(heads, 1, 2)


def run_blocks(model, x, time, kwargs, rotate):
    chunks = x.chunk(4, dim=1)
    for block in model.blocks:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation + kwargs["e"]
        ).chunk(6, dim=1)
        tokens = [block.norm1(t) * (1 + scale) + shift for t in chunks]
        outputs = attention(
            block.self_attn, tokens, kwargs["grid_sizes"], kwargs["freqs"], rotate
        )
        updated = []
        for t, output in zip(chunks, outputs):
            t = t + block.self_attn.o(output.bfloat16().flatten(2)) * gate
            t = t + block.cross_attn(
                block.norm3(t), kwargs["context"], kwargs["context_lens"]
            )
            updated.append(
                t + block.ffn(block.norm2(t) * (1 + ff_scale) + ff_shift) * ff_gate
            )
        chunks = updated
        del tokens, outputs
    return torch.cat([model.head(t, time) for t in chunks], dim=1)
