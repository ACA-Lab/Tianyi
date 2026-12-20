"""Control the accumulation and bias rounding in the UNet and VAE."""

from functools import partial

from torch import nn
from torch.nn import functional as F

from tianyi.platforms.MLU_590.dreammat.layers import convolution
from tianyi.platforms.MLU_590.trinart_cuda_successor.infer import group_norm, input_conv
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project


def channel_blocks(values):
    return values.reshape(-1, 10, 32, 9).transpose(2, 3).reshape(-1, 2880)


def first_conv(layer):
    weight = channel_blocks(layer.weight.detach().cpu())
    bias = layer.bias.detach().cpu()

    def forward(x):
        # Guidance branches are identical until the first cross-attention block.
        patches = F.unfold(x[:1].cpu().float(), 3, padding=1).transpose(1, 2)
        result = project(channel_blocks(patches), weight.T).half() + bias
        image = result.T.reshape(1, 320, 64, 64)
        return image.repeat(len(x), 1, 1, 1).to(x.device)

    return forward


def output_conv(layer, x):
    patches = F.unfold(x, 3, padding=1).transpose(1, 2)
    result = channel_blocks(patches) @ channel_blocks(layer.weight).T
    return (
        (result + layer.bias).view(len(x), 64, 64, 4).permute(0, 3, 1, 2).contiguous()
    )


def spatial_conv(layer, x):
    patches = F.unfold(x.float(), 3, padding=1, stride=layer.stride)
    result = layer.weight.float().flatten(1) @ patches
    height = (x.size(2) - 1) // layer.stride[0] + 1
    return (result.half() + layer.bias[:, None]).view(
        len(x), layer.out_channels, height, -1
    )


def install(pipe):
    unet = pipe.unet
    first = unet.down_blocks[0].resnets[0]
    for model in (unet, pipe.vae.post_quant_conv, pipe.vae.decoder):
        for layer in model.modules():
            if isinstance(layer, nn.GroupNorm):
                layer.forward = partial(
                    group_norm, layer, on_cpu=layer in (first.norm1, first.norm2)
                )
            elif isinstance(layer, nn.Conv2d) and layer.bias is not None:
                layer.forward = partial(convolution, layer)

    unet.conv_in.forward = partial(input_conv, unet.conv_in)
    unet.conv_out.forward = partial(output_conv, unet.conv_out)
    for name, layer in unet.named_modules():
        if (
            isinstance(layer, nn.Conv2d)
            and layer.kernel_size == (3, 3)
            and layer.out_channels == 1280
            and name != "up_blocks.1.upsamplers.0.conv"
        ):
            layer.forward = partial(spatial_conv, layer)
    downsample = unet.down_blocks[1].downsamplers[0].conv
    downsample.forward = partial(spatial_conv, downsample)
    first.conv1.forward = first_conv(first.conv1)
    first.conv2.forward = first_conv(first.conv2)
    first.nonlinearity.forward = lambda x: F.silu(x.cpu()).to(x.device)
