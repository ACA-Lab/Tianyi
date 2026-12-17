"""Exchange image heads across two MLU590s and keep text tokens on both ranks."""

import torch
import torch.distributed as dist
from torch.nn.functional import scaled_dot_product_attention


def gather(tensor, dim):
    tensor = tensor.contiguous()
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, tensor)
    return torch.cat(parts, dim=dim)


def exchange(tensor, scatter, concat):
    parts = tensor.chunk(dist.get_world_size(), dim=scatter)
    send = torch.stack(parts)
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send)
    return torch.cat(received.unbind(), dim=concat)


def parallel_attention(q, k, v, *, img_q_len, img_kv_len, cu_seqlens_q, cu_seqlens_kv):
    def split(tensor, image_length, text_end):
        image = exchange(tensor[:, :image_length], 2, 1)
        text = tensor[:, image_length:text_end].chunk(dist.get_world_size(), dim=2)
        tokens = torch.cat((image, text[dist.get_rank()]), dim=1)
        return tokens.transpose(1, 2), tensor[:, text_end:].transpose(1, 2)

    query, pad_q = split(q, img_q_len, cu_seqlens_q[1])
    key, pad_k = split(k, img_kv_len, cu_seqlens_kv[1])
    value, pad_v = split(v, img_kv_len, cu_seqlens_kv[1])
    attended = scaled_dot_product_attention(query, key, value).transpose(1, 2)
    boundary = img_q_len * dist.get_world_size()
    image = exchange(attended[:, :boundary], 1, 2)
    text = gather(attended[:, boundary:], 2)
    # HunyuanVideo attends to the padding segment separately.
    padding = scaled_dot_product_attention(pad_q, pad_k, pad_v).transpose(1, 2)
    return torch.cat((image, text, padding), dim=1).flatten(2)
