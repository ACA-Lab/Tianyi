"""Generate Kohaku XL Epsilon images on MetaX C500."""

from functools import partial
from pathlib import Path

from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.kohaku_xl_epsilon import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


def accumulate(layer, x):
    weight = layer.weight.float()
    bias = layer.bias.float() if layer.bias is not None else None
    if isinstance(layer, nn.GroupNorm):
        result = F.group_norm(x.float(), layer.num_groups, weight, bias, layer.eps)
    elif isinstance(layer, nn.LayerNorm):
        result = F.layer_norm(
            x.float(), layer.normalized_shape, weight, bias, layer.eps
        )
    elif isinstance(layer, nn.Conv2d):
        patches = F.unfold(
            x.float(), layer.kernel_size, layer.dilation, layer.padding, layer.stride
        )
        projected = F.linear(
            patches.transpose(1, 2).contiguous(), weight.flatten(1), bias
        )
        height, width = x.shape[-2:]
        result = (
            projected.transpose(1, 2)
            .reshape(
                len(x),
                layer.out_channels,
                height // layer.stride[0],
                width // layer.stride[1],
            )
            .contiguous()
        )
    else:
        result = F.linear(x.float(), weight, bias)
    return result.to(x.dtype)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    scheduler = pipe.scheduler
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    # Accumulate within each U-Net operation in FP32 and return FP16 activations.
    for layer in pipe.unet.modules():
        if isinstance(layer, (nn.GroupNorm, nn.LayerNorm)) or type(layer) in (
            nn.Linear,
            nn.Conv2d,
        ):
            layer.forward = partial(accumulate, layer)
    return pipe


if __name__ == "__main__":
    with sdpa_kernel(SDPBackend.MATH):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
