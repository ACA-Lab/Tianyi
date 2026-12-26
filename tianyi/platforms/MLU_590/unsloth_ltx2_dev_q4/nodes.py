"""Match LTX-2 video and audio input projection rounding on MLU590."""

from functools import partial, wraps

import torch
from comfy.model_base import LTXAV

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.ltx_ancestral import install_gguf_sampler
from tianyi.platforms.MLU_590.ltx_rms_norm import install_bf16_rms_norm


def add_toward_zero(total, part):
    # Step back one FP32 value if the rounded sum overshot the exact sum.
    value = total + part
    delta = value - total
    residual = (total - (value - delta)) + (part - delta)
    bits = value.contiguous().view(torch.int32)
    return (bits - (value * residual < 0).int()).view(torch.float32)


def project(layer, args, output, *, video):
    (x,) = args
    weight, bias = layer.cast_bias_weight(x)
    x = x.float()
    columns = weight.float().T
    total = x[..., :16] @ columns[:16]
    for start in range(16, x.shape[-1], 16):
        block = slice(start, start + 16)
        total = add_toward_zero(total, x[..., block] @ columns[block])
    # Only the video projection rounds to BF16 before adding the bias.
    if video:
        return total.bfloat16() + bias
    return (total + bias.float()).bfloat16()


initialize = LTXAV.__init__


@wraps(initialize)
def init_model(self, *args, **kwargs):
    initialize(self, *args, **kwargs)
    if not hasattr(self, "diffusion_model"):
        return
    net = self.diffusion_model
    net.patchify_proj.register_forward_hook(partial(project, video=True))
    net.audio_patchify_proj.register_forward_hook(partial(project, video=False))


install_bf16_rms_norm()
install_gguf_sampler(partial(normal_noise, positive_radius=True))
LTXAV.__init__ = init_model

NODE_CLASS_MAPPINGS = {}
