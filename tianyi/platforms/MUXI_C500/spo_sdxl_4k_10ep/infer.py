"""Generate images with SPO SDXL 4k-p 10ep on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.spo_sdxl_4k_10ep.timesteps import install_schedule


def group_norm(layer, x):
    groups = layer.num_groups
    values = x.float().reshape(len(x), groups, x.size(1) // groups, -1)
    mean = values.mean((2, 3), keepdim=True).half().float()
    variance = values.var((2, 3), correction=0, keepdim=True)
    inv_std = (variance + layer.eps).rsqrt().half().float()
    scale = inv_std * layer.weight.float().view(1, groups, -1, 1)
    shift = layer.bias.float().view(1, groups, -1, 1) - scale * mean
    return torch.addcmul(shift, values, scale).half().view_as(x)


def convolution(layer):
    weight = layer.weight.detach().float().flatten(1).contiguous()
    bias = layer.bias.detach().float()

    def forward(x):
        columns = F.unfold(
            x.float(), layer.kernel_size, padding=layer.padding, stride=layer.stride
        )
        output = F.linear(columns.transpose(1, 2).contiguous(), weight, bias)
        height, width = x.shape[-2:]
        stride = layer.stride[0]
        return (
            output.transpose(1, 2)
            .reshape(len(x), layer.out_channels, height // stride, width // stride)
            .contiguous()
            .half()
        )

    return forward


def split_projection(layer, x):
    # The first half of the SDXL feed-forward projection is stored before reduction.
    left, right = x.float().chunk(2, dim=-1)
    w_left, w_right = layer.weight.float().chunk(2, dim=1)
    first = F.linear(left.contiguous(), w_left.contiguous())
    second = F.linear(right.contiguous(), w_right.contiguous())
    return (second + layer.bias.float() + first.half().float()).half()


def clip_attention(forward, *args, **kwargs):
    def cast(x, dtype):
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x

    outputs = forward(
        *(cast(x, torch.float32) for x in args),
        **{key: cast(x, torch.float32) for key, x in kwargs.items()},
    )
    return tuple(cast(x, torch.float16) for x in outputs)


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_sdxl(config)
    unet = pipe.unet
    install_schedule(pipe)
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn.float()
        attention.forward = partial(clip_attention, attention.forward)

    for layer in unet.down_blocks.modules():
        if isinstance(layer, torch.nn.GroupNorm):
            layer.forward = partial(group_norm, layer)

    # Use FP32 accumulation for the bottleneck convolutions, its input and the output.
    blocks = (unet.down_blocks[2], unet.mid_block, unet.up_blocks[0])
    layers = [unet.down_blocks[1].downsamplers[0].conv, unet.conv_out]
    for block in blocks:
        for resnet in block.resnets:
            layers.extend((resnet.conv1, resnet.conv2))
    for layer in layers:
        layer.forward = convolution(layer)
    for name, layer in unet.named_modules():
        if name.endswith(".ff.net.0.proj") and layer.in_features == 1280:
            layer.forward = partial(split_projection, layer)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).parents[3] / "models/spo_sdxl_4k_10ep/config.json",
        __doc__,
    )
