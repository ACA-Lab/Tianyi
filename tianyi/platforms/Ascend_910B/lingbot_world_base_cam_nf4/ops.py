import torch
import torch_npu

from tianyi.platforms.Ascend_910B.noise import sfu_noise


def initial_noise(*shape, generator, dtype, device):
    values = sfu_noise(shape, generator=generator, dtype=dtype, device="cpu")
    # The final shift of a standard normal draw turns negative zero into positive zero.
    return values.add_(0.0).to(device)


def flash_attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.shape[0] != 1 or window_size != (-1, -1):
        raise ValueError("Expected one video with full attention")
    if k_lens is not None:
        length = int(k_lens[0])
        k, v = k[:, :length], v[:, :length]
    dtype = q.dtype
    query, key, value = (
        x.transpose(1, 2)
        .to(torch.bfloat16 if x.dtype == torch.float32 else x.dtype)
        .contiguous()
        for x in (q, k, v)
    )
    output = torch.empty_like(query)
    for start in range(0, query.shape[2], 4096):
        rows = slice(start, start + 4096)
        output[:, :, rows] = torch_npu.npu_fusion_attention(
            query[:, :, rows].contiguous(),
            key,
            value,
            query.shape[1],
            "BNSD",
            scale=query.shape[-1] ** -0.5,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=2147483647,
            sparse_mode=0,
            inner_precise=0,
        )[0]
    return output.transpose(1, 2).contiguous().to(dtype)


def vae_attention(q, k, v):
    """Keep the VAE softmax in FP32 without allocating the full attention matrix."""
    output = torch.empty_like(q)
    scale = q.shape[-1] ** -0.5
    for start in range(0, q.shape[-2], 512):
        rows = slice(start, start + 512)
        scores = q[..., rows, :].contiguous() @ k.transpose(-1, -2)
        output[..., rows, :] = torch.softmax(scores * scale, dim=-1) @ v
    return output
