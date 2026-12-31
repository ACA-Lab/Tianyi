import torch.nn.functional as F
from torch import nn


class TimeLinear(nn.Linear):
    """Keep BF16 parameters while projecting the FP32 timestep embedding."""

    def forward(self, x):
        return F.linear(x, self.weight.float(), self.bias.float())


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if tuple(window_size) != (-1, -1) or (
        k_lens is not None and not (k_lens == k.size(1)).all()
    ):
        raise ValueError("VideoCoF needs full attention without padding")
    x = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return x.transpose(1, 2).contiguous()
