"""Generate images with SeaArt Furry XL on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.seaart_furry_xl import infer
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import (
    clip_layer_norm,
    widen_residual,
)
from tianyi.platforms.MUXI_C500.t2i_adapter_openpose_sdxl.infer import conv3x3
from tianyi.platforms.MUXI_C500.xinsir_scribble_sdxl.infer import group_norm


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    clip = pipe.text_encoder.text_model
    clip.encoder.layers[0].register_forward_pre_hook(widen_residual)
    for layer in clip.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(clip_layer_norm, layer)

    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)
        elif isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
