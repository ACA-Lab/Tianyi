"""Generate images with Stable Cascade on MetaX C500."""

from pathlib import Path
from types import MethodType

from torch.nn.functional import conv2d

from tianyi.models.stable_cascade import infer
from tianyi.models.text_to_image import run_cli


def fp32_classifier_conv(layer, value):
    bias = layer.bias.float() if layer.bias is not None else None
    return conv2d(
        value.float(),
        layer.weight.float(),
        bias,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    ).to(value.dtype)


def load_pipeline(config):
    model = infer.load_pipeline(config)
    conv = model.prior.prior.clf[1]
    conv.forward = MethodType(fp32_classifier_conv, conv)
    return model


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
