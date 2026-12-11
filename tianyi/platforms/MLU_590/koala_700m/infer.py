"""Generate images with KOALA 700M on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

FP32_CONVOLUTIONS = (
    "down_blocks.1.downsamplers.0.conv",
    "down_blocks.2.resnets.0.conv1",
    "down_blocks.2.resnets.0.conv2",
    "up_blocks.0.resnets.0.conv1",
    "up_blocks.0.resnets.0.conv2",
    "up_blocks.0.resnets.1.conv1",
    "up_blocks.0.resnets.1.conv2",
    "conv_out",
)


def use_fp32_convolution(layer):
    from torch.nn.functional import unfold

    weight = layer.weight.detach().float().flatten(1)
    bias = layer.bias.detach().float() if layer.bias is not None else None

    def forward(tensor):
        columns = unfold(
            tensor.float(),
            layer.kernel_size,
            layer.dilation,
            layer.padding,
            layer.stride,
        )
        output = weight @ columns
        if bias is not None:
            output = output + bias[None, :, None]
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
        return output.reshape(tensor.shape[0], layer.out_channels, height, width).to(
            tensor.dtype
        )

    layer.forward = forward


def load_model(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    from tianyi.models.stable_diffusion_xl import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    pipe = load_pipeline(config, device="mlu:0")
    for name in FP32_CONVOLUTIONS:
        use_fp32_convolution(pipe.unet.get_submodule(name))
    set_precision()
    return pipe


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/koala_700m/config.json"
    run_cli(load_model, config, __doc__)
