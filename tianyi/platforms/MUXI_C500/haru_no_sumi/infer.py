"""Generate Haru no Sumi illustrations on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import PNDMScheduler
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
from diffusers.utils.torch_utils import randn_tensor
from torch.nn import functional as F

from tianyi.models.haru_no_sumi import infer
from tianyi.platforms.MUXI_C500.clip_norm import clip_layer_norm
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal
from tianyi.platforms.MUXI_C500.van_gogh_diffusion.infer import attention, group_norm


def draw_noise(shape, *, generator, device, dtype):
    # Advance the C500 generator and use A100 rounding for the initial PNDM noise.
    noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), noise.numel(), positive_zero=True)
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def spatial_conv(layer, x):
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    output = output.half() + layer.bias[None, :, None, None]
    return output.contiguous(memory_format=torch.channels_last)


def spatial_layers(unet):
    down, up = unet.down_blocks, unet.up_blocks
    yield down[1].downsamplers[0].conv
    yield down[2].downsamplers[0].conv
    yield up[0].upsamplers[0].conv
    for block in (down[2], down[3], unet.mid_block, up[0], up[1]):
        for resnet in block.resnets:
            yield resnet.conv1
            yield resnet.conv2
    yield unet.conv_out


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = infer.load_pipeline(config)
    # The A100 run used PNDM. The single-file loader can default to DDIM.
    pipe.scheduler = PNDMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        skip_prk_steps=True,
        steps_offset=1,
    )
    for module in pipe.text_encoder.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.forward = partial(clip_layer_norm, module)
    for layer in pipe.unet.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            eps = torch.tensor(layer.eps, dtype=torch.float16).item()
            layer.forward = partial(group_norm, layer, eps)
    for layer in spatial_layers(pipe.unet):
        layer.forward = partial(spatial_conv, layer)
    return pipe


if __name__ == "__main__":
    with (
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw_noise),
        patch.object(F, "scaled_dot_product_attention", attention),
    ):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
