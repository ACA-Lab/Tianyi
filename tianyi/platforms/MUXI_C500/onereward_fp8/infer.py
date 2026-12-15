"""Fill a source image with OneReward FP8 on MetaX C500."""

from functools import partial
from pathlib import Path

import peft.tuners.lora.model as lora
from torch import nn
from torch.nn import functional as F

from tianyi.models import onereward_fill
from tianyi.models.image_to_image import run_cli
from tianyi.models.onereward_fp8 import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_rounded_clip_weights


def _conv_then_bias(layer, x):
    # Round the convolution to BF16 before adding the channel bias.
    output = F.conv2d(
        x, layer.weight, None, layer.stride, layer.padding, layer.dilation, layer.groups
    )
    return output + layer.bias.view(1, -1, 1, 1)


def load_pipeline(config):
    pipe = onereward_fill.load_pipeline(config)
    use_rounded_clip_weights(pipe.text_encoder.encoder)
    for layer in pipe.vae.encoder.modules():
        if isinstance(layer, nn.Conv2d) and layer.bias is not None:
            layer.forward = partial(_conv_then_bias, layer)
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        load_pipeline,
        onereward_fill.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
