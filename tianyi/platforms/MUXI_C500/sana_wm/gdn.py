"""Causal short convolution and bidirectional GDN state updates for SANA-WM."""

import torch
import torch.nn.functional as F
from torch import nn


class ShortConvolution(nn.Module):
    def __init__(self, hidden_size, kernel_size, activation=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size))
        self.bias = None
        self.activation = activation

    def forward(self, x):
        padded = F.pad(x.transpose(1, 2), (self.weight.shape[-1] - 1, 0))
        y = F.conv1d(padded, self.weight, groups=x.shape[-1]).transpose(1, 2)
        if self.activation is not None:
            y = self.activation(y)
        return y, None


def bidirectional_scan(matrix, update, decay, matrix_z=None, update_z=None):
    """Sum forward and reverse histories for the video and camera branches."""
    heads, frames, width, _ = matrix.shape
    decay = decay.reshape(heads, frames).float()
    history = torch.empty_like(matrix, dtype=torch.float32)
    # The camera branch passes an unused pointer to the Phase C kernel.
    history_z = matrix.new_empty(1, dtype=torch.float32)
    if matrix_z is not None:
        history_z = history.new_empty(heads, frames, width)

    def scan(indices, reverse):
        state = history.new_zeros(heads, width, width)
        if matrix_z is not None:
            z = history.new_zeros(heads, width)
        for i in indices:
            scale = decay[:, i, None]
            # Round the recurrent input to BF16 before the FP32 product.
            product = torch.bmm(matrix[:, i].float(), state.to(matrix.dtype).float())
            state = scale[:, :, None] * product + update[:, i].float()
            if reverse:
                history[:, i - 1].add_(state)
            else:
                history[:, i] = state
            if matrix_z is not None:
                z = scale * (matrix_z[:, i] * z[:, None]).sum(dim=2) + update_z[:, i]
                if reverse:
                    history_z[:, i - 1].add_(z)
                else:
                    history_z[:, i] = z

    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        scan(range(frames), False)
        scan(range(frames - 1, 0, -1), True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return history, history_z
