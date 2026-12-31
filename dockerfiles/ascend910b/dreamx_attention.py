import torch.nn.functional as F


def attention(q, k, v, k_lens=None):
    if k_lens is not None:
        raise ValueError("DreamX autoregressive attention requires unpadded keys")
    x = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return x.transpose(1, 2).contiguous()


flash_attention = attention
