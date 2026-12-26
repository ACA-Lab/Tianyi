"""MLU implementation of original CUDA GEMV_AWQ, with interleaved modulation."""

import torch


def awq_gemv(x, quantized_weight, scales, scaled_zeros, bias):
    assert all(
        t.device.type == "mlu"
        for t in [x, quantized_weight, scales, scaled_zeros, bias]
    )
    dtype = x.dtype
    n, k = quantized_weight.shape
    groups = k // 64
    assert x.shape[-1] == k and scales.shape[0] >= groups
    # CUDA dequantize_s4 + __hfma2 uses the stored, already negative scaled zero.
    q = quantized_weight.reshape(n, groups, 64).float()
    w = (
        torch.addcmul(
            scaled_zeros[:groups].T.unsqueeze(-1).float(),
            q,
            scales[:groups].T.unsqueeze(-1).float(),
        )
        .to(dtype)
        .reshape(n, k)
    )
    rows = []
    for row in x.reshape(-1, k):
        # The official GEMV multiplies in BF16/FP16 before FP32 reduction.
        rows.append(((w * row).to(dtype).float().sum(-1).to(dtype) + bias).to(dtype))
    return torch.stack(rows).reshape(*x.shape[:-1], n)


def split_modulation(interleaved, splits):
    """Original split_mod<S>: channels are [hidden,S], not [S,hidden].

    Stored biases already contain +1 for scale slots (1 and S-2). Do not add
    another one in the downstream norm modulation.
    """
    assert interleaved.device.type == "mlu" and interleaved.shape[-1] % splits == 0
    return interleaved.reshape(*interleaved.shape[:-1], -1, splits).unbind(-1)
