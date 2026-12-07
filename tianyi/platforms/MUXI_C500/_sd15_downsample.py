"""C500 implementation of the stride-two SD 1.5 downsampling convolution."""

from functools import partial

from torch.nn.functional import linear, unfold


def _downsample(layer, weight, bias, value):
    columns = unfold(
        value.float(), layer.kernel_size, layer.dilation, layer.padding, layer.stride
    )
    result = linear(columns.transpose(1, 2).contiguous(), weight, bias)
    # This 3x3 convolution uses stride 2 and padding 1.
    height, width = ((size + 1) // 2 for size in value.shape[-2:])
    return (
        result.transpose(1, 2)
        .reshape(value.shape[0], layer.out_channels, height, width)
        .contiguous()
        .to(value.dtype)
    )


def use_fp32_downsample(unet):
    layer = unet.down_blocks[1].downsamplers[0].conv
    weight = layer.weight.detach().float().flatten(1).contiguous()
    bias = layer.bias.detach().float()
    layer.forward = partial(_downsample, layer, weight, bias)
