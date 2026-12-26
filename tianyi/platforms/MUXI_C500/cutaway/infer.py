"""Generate cutaway illustrations with a learned Stable Diffusion token."""

from functools import partial
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F

from tianyi.models.cutaway import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.charhelper.clip_sdpa import _text_attention
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def conv3x3(layer, x):
    # Keep the input projection in channel order. The other convolutions
    # accumulate each kernel position in groups of 16 channels.
    batch, channels, height, width = x.shape

    def pack(tensor):
        if channels == 4:
            return tensor.reshape(-1, 36)
        blocks = tensor.reshape(-1, channels // 16, 16, 9)
        return blocks.transpose(2, 3).reshape(-1, channels * 9)

    patches = F.unfold(x, 3, padding=1, stride=layer.stride).transpose(1, 2)
    # Round the FP16 product before adding the bias.
    output = torch.mm(pack(patches), pack(layer.weight).t()) + layer.bias
    rows = (height - 1) // layer.stride[0] + 1
    cols = (width - 1) // layer.stride[1] + 1
    return output.view(batch, rows, cols, -1).permute(0, 3, 1, 2).contiguous()


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = partial(_text_attention, attention, attention.forward)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3):
            layer.forward = MethodType(conv3x3, layer)
    prepare = pipe.prepare_latents

    def prepare_latents(
        batch_size, channels, height, width, dtype, device, generator, latents=None
    ):
        noise = prepare(
            batch_size, channels, height, width, dtype, device, generator, latents
        )
        values = normal(generator.initial_seed(), noise.numel())
        return noise.copy_(torch.from_numpy(values.astype("float16")).view_as(noise))

    pipe.prepare_latents = prepare_latents
    return pipe


if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, config, __doc__)
