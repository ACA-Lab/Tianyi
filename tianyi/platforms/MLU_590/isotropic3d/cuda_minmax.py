"""FP32 selection semantics for CUDA fminf/fmaxf at the no-grad DDA boundary."""

import torch

ABS_MASK = 0x7FFFFFFF
INF_WORD = 0x7F800000


def _select(a, b, *, smaller):
    if a.dtype != torch.float32 or b.dtype != torch.float32 or a.device != b.device:
        raise ValueError("DDA bound operands must be FP32 tensors on the same device")
    a_bits = a.contiguous().view(torch.int32)
    b_bits = b.contiguous().view(torch.int32)
    a_nan = (a_bits & ABS_MASK) > INF_WORD
    b_nan = (b_bits & ABS_MASK) > INF_WORD
    # Signed monotone key for numeric FP32 words, with -0 ordered below +0.
    # Reversing the magnitude bits for negative values also orders subnormals
    # without using a device floating-point operation that might flush them.
    ka = torch.where(a_bits < 0, a_bits ^ ABS_MASK, a_bits)
    kb = torch.where(b_bits < 0, b_bits ^ ABS_MASK, b_bits)
    wins = ka < kb if smaller else ka > kb
    choose_a = ~a_nan & (b_nan | wins)
    # Share the no-grad DDA contract. Integer selection preserves the chosen
    # operand's literal bits, including zero and subnormals.
    selected = torch.where(choose_a, a_bits, b_bits)
    return torch.where(a_nan & b_nan, 0x7FC00000, selected).view(torch.float32)


def fminf(a, b):
    return _select(a, b, smaller=True)


def fmaxf(a, b):
    return _select(a, b, smaller=False)
