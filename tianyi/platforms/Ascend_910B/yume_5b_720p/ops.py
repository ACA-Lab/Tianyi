import torch
import torch_npu

from tianyi.platforms.Ascend_910B.noise import sfu_noise


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if q.size(0) != 1 or tuple(window_size) != (-1, -1):
        raise ValueError("Yume-5B expects full attention for one clip")
    if k_lens is not None and int(k_lens.item()) != k.size(1):
        raise ValueError("Yume-5B expects unpadded keys")
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    output = torch_npu.npu_fusion_attention(
        q.to(dtype).contiguous(),
        k.to(dtype).contiguous(),
        v.to(dtype).contiguous(),
        q.size(2),
        "BSND",
        scale=q.size(-1) ** -0.5,
        keep_prob=1.0,
        pre_tockens=2147483647,
        next_tockens=2147483647,
    )
    return output[0].to(q.dtype)


def video_noise(*shape, generator, device, dtype):
    return sfu_noise(shape, generator=generator, device=device, dtype=dtype)


@torch.autocast("npu", enabled=False)
def rotate(x, freqs, ids_restore, ids_keep):
    """Apply rotary embeddings with pairs of real numbers on the NPU."""
    if ids_restore is not None or ids_keep is not None or x.size(0) != 1:
        raise ValueError("Yume-5B expects one unmasked clip")
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = freqs.unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
