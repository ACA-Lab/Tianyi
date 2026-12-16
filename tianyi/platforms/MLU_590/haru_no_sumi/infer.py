"""Generate ink illustrations with Haru no Sumi on MLU590."""

from functools import partial

import torch

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run
from tianyi.platforms.MLU_590.sdxl_precision import convolve


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.haru_no_sumi.infer import load_pipeline as load_haru

    torch.set_num_threads(4)
    pipe = load_haru(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    for layer in pipe.unet.modules():
        if type(layer) is torch.nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolve, layer)
    return pipe


if __name__ == "__main__":
    run(
        "haru_no_sumi",
        __doc__,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
