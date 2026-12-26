"""Generate images with Zipatrious XL v1.0b on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/zipatrious_xl_v1_0b/config.json"
FP32_CONVOLUTIONS = (
    "down_blocks.1.downsamplers.0.conv",
    "down_blocks.2.resnets.0.conv1",
    "down_blocks.2.resnets.0.conv2",
    "down_blocks.2.resnets.1.conv1",
    "down_blocks.2.resnets.1.conv2",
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
    "conv_out",
)


def use_fp32_convolution(layer):
    from torch.nn.functional import linear, unfold

    weight = layer.weight.detach().float().flatten(1).contiguous()
    bias = layer.bias.detach().float() if layer.bias is not None else None
    original = layer.forward

    def forward(tensor):
        if tensor.device.type != "mlu":
            return original(tensor)
        columns = unfold(
            tensor.float(),
            layer.kernel_size,
            layer.dilation,
            layer.padding,
            layer.stride,
        )
        output = linear(columns.transpose(1, 2).contiguous(), weight, bias)
        height, width = (
            (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
            for size, pad, dilation, kernel, stride in zip(
                tensor.shape[2:],
                layer.padding,
                layer.dilation,
                layer.kernel_size,
                layer.stride,
                strict=True,
            )
        )
        return (
            output.transpose(1, 2)
            .reshape(tensor.shape[0], layer.out_channels, height, width)
            .contiguous()
            .to(tensor.dtype)
        )

    layer.forward = forward


def load_pipeline(config):
    for package in ("deepspeed", "xformers", "transformer_engine", "mistral_common"):
        sys.modules[package] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load_sdxl(config, device="mlu:0")
    for name in FP32_CONVOLUTIONS:
        use_fp32_convolution(pipe.unet.get_submodule(name))
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
