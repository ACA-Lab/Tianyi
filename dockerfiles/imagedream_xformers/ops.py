"""Use SDPA for ImageDream's three-dimensional attention inputs."""

from torch.nn.functional import scaled_dot_product_attention


def memory_efficient_attention(q, k, v, attn_bias=None, op=None):
    if attn_bias is not None or op is not None:
        raise NotImplementedError("ImageDream expects default attention without a bias")
    if any(tensor.device.type != "mlu" for tensor in (q, k, v)):
        raise ValueError("ImageDream attention tensors must be on MLU")
    return scaled_dot_product_attention(q, k, v)
