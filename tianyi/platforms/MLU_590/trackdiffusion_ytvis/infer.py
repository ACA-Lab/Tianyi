"""Run TrackDiffusion's ModelScope UNet with empty track slots on MLU590."""

import sys
from functools import partial

from torch import nn

from tianyi.platforms.MLU_590.a100_noise import draw_fp16_latents
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.precision import set_precision


def convolve(module, x):
    # Round the convolution to FP16 before adding the channel bias.
    output = module._conv_forward(x, module.weight, None)
    return output + module.bias.view(1, -1, *([1] * (output.ndim - 2)))


def prepare(pipe):
    from diffusers.models.lora import LoRACompatibleConv
    from pipelines import pipeline_text_to_video_synth

    pipeline_text_to_video_synth.randn_tensor = draw_fp16_latents
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    for layer in pipe.unet.modules():
        if type(layer) not in (nn.Conv2d, nn.Conv3d, LoRACompatibleConv):
            continue
        if layer.bias is not None and getattr(layer, "lora_layer", None) is None:
            layer.forward = partial(convolve, layer)


if __name__ == "__main__":
    for backend in ("deepspeed", "bitsandbytes", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.trackdiffusion_ytvis.infer import main

    set_precision()
    main(device="mlu:0", prepare=prepare)
