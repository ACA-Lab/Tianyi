"""Generate images with LongCat-Image on MLU590."""

from pathlib import Path
from types import MethodType

import torch
import torch_mlu  # noqa: F401

from tianyi.models.longcat_image_pipeline import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def project(layer, x):
    if x.dtype != torch.bfloat16:
        return torch.nn.Linear.forward(layer, x)
    # Round the matrix product to BF16 before adding the bias.
    return torch.nn.functional.linear(x, layer.weight).add_(layer.bias)


def load_model(config):
    torch.set_num_threads(6)
    set_precision()
    pipe = load_pipeline(config, device="mlu:0")
    for layer in pipe.transformer.modules():
        if type(layer) is torch.nn.Linear and layer.bias is not None:
            layer.forward = MethodType(project, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_model, Path(__file__).with_name("config.json"), __doc__)
