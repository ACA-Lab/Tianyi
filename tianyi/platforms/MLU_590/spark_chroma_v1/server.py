"""Match PyTorch 2.6 BF16 normalization and Chroma's fixed modulation indices."""

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.timestep_embedding import timestep_frequencies


def prepare():
    import comfy.ldm.chroma.model as chroma
    import comfy.model_management as management

    torch.backends.cnnl.benchmark = False
    supports_fp64 = management.supports_fp64
    original_norm = F.rms_norm
    embedding = chroma.timestep_embedding
    # The 32-channel index uses every eighth frequency of the 256-channel table.
    frequencies = timestep_frequencies(256)[::8].contiguous()

    def has_fp64(device=None):
        if device is None or torch.device(device).type == "mlu":
            return False
        return supports_fp64(device)

    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if (
            input.device.type != "mlu"
            or input.dtype != torch.bfloat16
            or eps is not None
            or tuple(normalized_shape) not in ((128,), (5120,))
            or weight is None
        ):
            return original_norm(input, normalized_shape, weight, eps)

        # PyTorch 2.6 uses the input epsilon and rounds before multiplying by weight.
        x = input.float()
        variance = x.square().mean(-1, keepdim=True)
        scale = torch.rsqrt(variance.add_(torch.finfo(input.dtype).eps))
        return (x * scale).to(input.dtype) * weight

    def timestep_embedding(t, dim, max_period=10000, time_factor=1000.0):
        if (
            dim == 32
            and not t.is_floating_point()
            and max_period == 10000
            and time_factor == 1000.0
        ):
            angles = (t * time_factor).cpu().float()[:, None] * frequencies
            return torch.cat((angles.cos(), angles.sin()), dim=-1).to(t.device)
        return embedding(t, dim, max_period, time_factor)

    management.supports_fp64 = has_fp64
    F.rms_norm = rms_norm
    chroma.timestep_embedding = timestep_embedding


if __name__ == "__main__":
    run(prepare)
