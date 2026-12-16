"""ComfyUI encoder node for the Klein 4B reference image."""

import torch
from nodes import VAEEncode
from torch.nn import functional as F


def project_rgb(x, weight, bias):
    # Accumulate the 3 × 3 projection and bias in FP32 before rounding to BF16.
    with torch.autocast("cuda", enabled=False):
        pixels = F.unfold(x.float(), kernel_size=3, padding=1)
        projected = weight.float().flatten(1) @ pixels + bias.float()[None, :, None]
        image = projected.reshape(x.shape[0], weight.shape[0], *x.shape[-2:])
        return image.to(dtype=x.dtype, memory_format=torch.channels_last)


class KleinVAEEncodeC500(VAEEncode):
    def encode(self, vae, pixels):
        torch.backends.cuda.matmul.allow_tf32 = False
        layer = vae.first_stage_model.encoder.conv_in
        layer._conv_forward = project_rgb
        return super().encode(vae, pixels)


NODE_CLASS_MAPPINGS = {"KleinVAEEncodeC500": KleinVAEEncodeC500}
