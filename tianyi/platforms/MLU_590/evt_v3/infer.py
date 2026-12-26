"""Generate images with Evt V3 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_pretrained

CONFIG = Path(__file__).resolve().parents[3] / "models/evt_v3/config.json"


def use_fp32_accumulation(layer):
    from torch.nn.functional import linear, unfold

    def conv(tensor, weight, bias):
        patches = unfold(tensor, 3, padding=layer.padding, stride=layer.stride)
        output = linear(patches.transpose(1, 2).float(), weight.flatten(1).float())
        # Round the dot product to FP16 before adding the bias.
        output = output.half() + bias
        height = (tensor.size(2) + 2 * layer.padding[0] - 3) // layer.stride[0] + 1
        return (
            output.transpose(1, 2)
            .reshape(tensor.size(0), layer.out_channels, height, -1)
            .contiguous()
        )

    layer._conv_forward = conv


def load_model(config):
    from torch.nn import Conv2d

    pipe = load_pretrained(config, upcast_vae=True)
    for layer in pipe.unet.modules():
        if isinstance(layer, Conv2d) and layer.kernel_size == (3, 3):
            use_fp32_accumulation(layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_model, CONFIG, __doc__)
