"""Matrix-Game noise and single-device attention for 13-frame clips."""

import torch
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise


def initial_noise(shape, *, generator, device, dtype):
    # Advance the pipeline generator before replacing the initial sample.
    native = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal_noise(generator.initial_seed(), 0, native.numel())
    return torch.from_numpy(values).reshape(shape).to(dtype=dtype).to(device)


def packed_sdpa(q, k, v, cu_q, cu_kv):
    # Each CFG row fills one sequence, with no padding after its last token.
    bounds = [0, 6384, 6384, 12768, 12768]
    if cu_q.tolist() != bounds or cu_kv.tolist() != bounds:
        raise ValueError("Expected two unpadded Matrix-Game sequences")
    for tensor in (q, k, v):
        if tensor.shape != (2, 6384, 24, 128) or tensor.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 attention for 13 frames at 832 x 480")
    inputs = [tensor.contiguous().transpose(1, 2) for tensor in (q, k, v)]
    backend = torch.ops.aten._fused_sdp_choice.default(
        *inputs, None, 0.0, False, scale=None, enable_gqa=False
    )
    if backend != 4:
        raise RuntimeError("Matrix-Game requires the native MLU SDPA backend")
    output = F.scaled_dot_product_attention(*inputs)
    return output.transpose(1, 2).contiguous().flatten(2)
