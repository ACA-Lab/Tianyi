import torch
import torch.nn.functional as F


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if tuple(window_size) != (-1, -1):
        raise ValueError("DreamX-World uses global attention")
    mask = None
    if k_lens is not None and not (k_lens == k.size(1)).all():
        positions = torch.arange(k.size(1), device=k.device)
        mask = positions[None, None, None, :] < k_lens.to(k.device)[:, None, None, None]
    x = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    )
    return x.transpose(1, 2).contiguous()


flash_attention = attention
