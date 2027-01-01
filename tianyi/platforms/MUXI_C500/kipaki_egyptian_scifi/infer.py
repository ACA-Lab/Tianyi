"""Generate images with the Kipaki embedding on MetaX C500."""

from pathlib import Path

import torch.nn.functional as F
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.kipaki_egyptian_scifi import infer
from tianyi.platforms.MUXI_C500._fp16_diffusion import configure_sd21


def layer_norm(layer, x):
    return F.layer_norm(
        x.half().float(),
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).half()


def group_norm(layer, x):
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, -1, x.shape[2] * x.shape[3])
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    bias = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    # Round the affine result once to FP32 before returning to FP16.
    output = values.double() * scale.double() + bias.double()
    return output.float().half().view_as(x).contiguous()


def conv3x3(layer, x):
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    output = layer.weight.float().flatten(1) @ patches
    height, width = x.shape[-2:]
    output = output.view(
        len(x), layer.out_channels, height // layer.stride[0], width // layer.stride[1]
    )
    return output.half() + layer.bias[None, :, None, None]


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
    pipe = infer.load_pipeline({**config, "base_weight_format": "bin"})
    return configure_sd21(pipe, CLIPAttention.forward)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
