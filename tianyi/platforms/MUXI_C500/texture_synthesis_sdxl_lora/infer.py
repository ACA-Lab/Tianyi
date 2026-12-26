"""Generate textures with the SDXL Texture Synthesis LoRA on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from diffusers.pipelines.stable_diffusion_xl import pipeline_stable_diffusion_xl
from peft.tuners.lora import model as lora

from tianyi.models.texture_synthesis_sdxl_lora import infer
from tianyi.platforms.MUXI_C500.kipaki_egyptian_scifi.infer import layer_norm
from tianyi.platforms.MUXI_C500.proteus_v0_1.infer import draw_noise


def conv3x3(layer, x):
    patches = F.unfold(x, 3, padding=layer.padding, stride=layer.stride)
    rows = patches.transpose(1, 2).reshape(-1, patches.size(1))
    # Round the product to FP16 before adding the bias.
    output = F.linear(rows.float(), layer.weight.flatten(1).float()).half() + layer.bias
    height, width = x.shape[-2:]
    return output.view(
        len(x), height // layer.stride[0], width // layer.stride[1], layer.out_channels
    ).permute(0, 3, 1, 2)


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    pipe = infer.load_pipeline(config)
    for layer in pipe.unet.modules():
        if type(layer) is torch.nn.Conv2d and layer.kernel_size == (3, 3):
            layer.forward = partial(conv3x3, layer)
    for layer in pipe.text_encoder_2.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.forward = partial(layer_norm, layer)
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_stable_diffusion_xl, "randn_tensor", draw_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
