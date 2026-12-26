"""Generate an image with Van Gogh Diffusion on MLU590."""

from functools import partial

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run
from tianyi.platforms.MLU_590.sdxl_precision import convolve
from tianyi.platforms.MLU_590.timestep_embedding import use_timestep_embedding


def project(layer, value):
    # Round each 128-channel partial product before accumulating in FP32.
    result = None
    for x, weight in zip(value.split(128, -1), layer.weight.split(128, -1)):
        part = F.linear(x.contiguous(), weight.contiguous()).float()
        result = part if result is None else result + part
    output = result.half()
    return output if layer.bias is None else output + layer.bias


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_pretrained(config)
    unet = pipe.unet
    use_timestep_embedding(unet.time_proj)
    use_centered_group_norm(unet)
    for name, layer in unet.named_modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolve, layer)
        elif layer is unet.time_embedding.linear_1 or (
            name.endswith(("attn2.to_k", "attn2.to_v"))
            and layer.in_features == 768
            and layer.out_features == 320
        ):
            layer.forward = partial(project, layer)
    return pipe


if __name__ == "__main__":
    run(
        "van_gogh_diffusion",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
