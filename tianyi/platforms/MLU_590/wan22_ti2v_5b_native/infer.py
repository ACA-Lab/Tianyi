"""Generate text-conditioned video with the native Wan2.2 TI2V model on MLU590."""

import torch
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.wan22_ti2v_5b_native.infer import main
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


def initial_noise(native, seed):
    # The native draw advances the MLU generator. Match CUDA's addition of a zero mean.
    values, _ = normal_noise(seed, native.numel())
    values += 0.0
    return torch.from_numpy(values).view_as(native).to(native.device)


def attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if window_size != (-1, -1) or q.shape[0] != 1:
        raise ValueError("Wan TI2V uses full attention with one video per request")
    length = int(k_lens[0]) if k_lens is not None else k.shape[1]
    dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    out = scaled_dot_product_attention(
        q.to(dtype).transpose(1, 2),
        k[:, :length].to(dtype).transpose(1, 2),
        v[:, :length].to(dtype).transpose(1, 2),
    )
    return out.transpose(1, 2).contiguous().to(q.dtype)


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    from wan import textimage2video
    from wan.modules import model

    rotate = streamed_rotation()

    def rope_apply(x, grid_sizes, freqs):
        (grid,) = grid_sizes.tolist()
        return rotate(x.float().contiguous(), phases(freqs, *grid), 4096)

    model.rope_apply = rope_apply
    model.flash_attention = attention
    textimage2video.initial_noise = initial_noise
    main()
