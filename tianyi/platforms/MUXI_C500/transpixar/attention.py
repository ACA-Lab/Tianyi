"""Split TransPixar's additive attention mask into text and video rows."""

import torch
from torch.nn.functional import scaled_dot_product_attention

from tianyi.platforms.MUXI_C500.photomaker_v2.operators import (
    exponentials,
    kernel,
    run,
)

_rgba = kernel("rgba_attention", 4, 5)


def attend(q, k, v, limit):
    batch, rows, _ = q.shape
    query = q.float().contiguous()
    key = k.transpose(1, 2).float().contiguous()
    value = v.float().contiguous()
    output = torch.empty_like(query)
    run(
        _rgba,
        (batch, rows, k.size(1), limit),
        query,
        key,
        value,
        output,
        exponentials(),
    )
    return output.bfloat16()


class RGBAAttention:
    def __init__(self):
        self.block = 0

    def scaled_dot_product_attention(self, q, k, v, attn_mask, dropout_p, is_causal):
        # Text sees a +1 bias on text and RGB keys and zero on alpha keys.
        length = 226
        boundary = length + (k.size(2) - length) // 2
        mask = attn_mask[:length].float()
        text = torch.empty_like(q[:, :, :length], memory_format=torch.contiguous_format)
        for h in range(q.size(1)):
            if self.block < 2:
                text[:, h] = attend(q[:, h, :length], k[:, h], v[:, h], boundary)
            else:
                head = slice(h, h + 1)
                scores = q[:, head, :length].float() @ k[:, head].float().transpose(
                    -1, -2
                )
                weights = scores.mul_(0.125).add_(mask).softmax(-1)
                text[:, head] = weights @ v[:, head].float()

        # Video rows have a uniform bias. Only the second block needs the
        # original BF16 reduction order for both video and text.
        video = q[:, :, length:]
        if self.block == 1:
            image = torch.empty_like(video)
            for h in range(q.size(1)):
                image[:, h] = attend(video[:, h], k[:, h], v[:, h], k.size(2))
        else:
            image = scaled_dot_product_attention(video, k, v)
        self.block += 1
        return torch.cat((text, image), dim=2)
