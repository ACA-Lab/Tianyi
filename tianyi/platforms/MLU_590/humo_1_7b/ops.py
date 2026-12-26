"""HuMo attention and the second-order UniPC corrector for MLU590."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if tuple(window_size) != (-1, -1):
        raise ValueError("HuMo 1.7B uses full attention")
    outputs = []
    for i, query in enumerate(q):
        length = int(k_lens[i]) if k_lens is not None else k.size(1)
        key = k[i, :length].transpose(0, 1).bfloat16()
        value = v[i, :length].transpose(0, 1).bfloat16()
        # Split only the queries so each chunk attends to the entire sequence.
        chunks = [
            scaled_dot_product_attention(chunk, key, value)
            for chunk in query.transpose(0, 1).bfloat16().split(2048, dim=1)
        ]
        outputs.append(torch.cat(chunks, dim=1).transpose(0, 1).to(q.dtype))
    return torch.stack(outputs)


def solve_2x2(matrix, rhs):
    a, b = matrix[0]
    c, d = matrix[1]
    determinant = a * d - b * c
    return torch.stack(
        (
            (rhs[0] * d - b * rhs[1]) / determinant,
            (a * rhs[1] - rhs[0] * c) / determinant,
        )
    )
