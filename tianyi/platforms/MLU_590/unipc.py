"""Solve the coefficient systems used by order-two UniPC on MLU."""

import torch


def solve(matrix, rhs):
    if matrix.shape == (1, 1):
        return rhs / matrix[0, 0]
    if matrix.shape != (2, 2):
        raise ValueError(
            f"Expected a UniPC coefficient matrix of size 1 or 2, got {matrix.shape}"
        )

    (a, b), (c, d) = matrix.unbind()
    first, second = rhs.unbind()
    det = a * d - b * c
    return torch.stack(((first * d - b * second) / det, (a * second - first * c) / det))
