"""Run selected C500 convolutions in FP32 and return the input dtype."""

from functools import partial

from torch.nn.functional import linear, unfold

_SD15_FP32_CONVOLUTIONS = (
    "conv_out",
    "down_blocks.1.downsamplers.0.conv",
    "down_blocks.2.downsamplers.0.conv",
    "down_blocks.2.resnets.0.conv1",
    "down_blocks.2.resnets.0.conv2",
    "down_blocks.2.resnets.1.conv1",
    "down_blocks.2.resnets.1.conv2",
    "down_blocks.3.resnets.0.conv1",
    "down_blocks.3.resnets.0.conv2",
    "down_blocks.3.resnets.1.conv1",
    "down_blocks.3.resnets.1.conv2",
    "mid_block.resnets.0.conv1",
    "mid_block.resnets.0.conv2",
    "mid_block.resnets.1.conv1",
    "mid_block.resnets.1.conv2",
    "up_blocks.0.resnets.0.conv1",
    "up_blocks.0.resnets.0.conv2",
    "up_blocks.0.resnets.1.conv1",
    "up_blocks.0.resnets.1.conv2",
    "up_blocks.0.resnets.2.conv1",
    "up_blocks.0.resnets.2.conv2",
    "up_blocks.0.upsamplers.0.conv",
    "up_blocks.1.resnets.0.conv1",
    "up_blocks.1.resnets.0.conv2",
    "up_blocks.1.resnets.1.conv1",
    "up_blocks.1.resnets.1.conv2",
    "up_blocks.1.resnets.2.conv1",
    "up_blocks.1.resnets.2.conv2",
)


def _conv2d(layer, weight, bias, value):
    columns = unfold(
        value.float(), layer.kernel_size, layer.dilation, layer.padding, layer.stride
    )
    result = linear(columns.transpose(1, 2).contiguous(), weight, bias)
    height, width = (
        (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
        for size, padding, dilation, kernel, stride in zip(
            value.shape[-2:],
            layer.padding,
            layer.dilation,
            layer.kernel_size,
            layer.stride,
            strict=True,
        )
    )
    return (
        result.transpose(1, 2)
        .reshape(value.shape[0], layer.out_channels, height, width)
        .contiguous()
        .to(value.dtype)
    )


def use_fp32_conv2d(layer):
    weight = layer.weight.detach().float().flatten(1).contiguous()
    bias = layer.bias.detach().float() if layer.bias is not None else None
    layer.forward = partial(_conv2d, layer, weight, bias)


def use_fp32_downsample(unet):
    use_fp32_conv2d(unet.down_blocks[1].downsamplers[0].conv)


def use_fp32_sd15_convolutions(unet):
    for name in _SD15_FP32_CONVOLUTIONS:
        use_fp32_conv2d(unet.get_submodule(name))
