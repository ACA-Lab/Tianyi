"""Generate QR art with ControlNet and Stable Diffusion 2.1 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.qrcode_controlnet_sd21 import infer

from .precision import configure


def load_pipeline(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = infer.load_pipeline(config)
    configure(pipe)
    return pipe


if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, infer.generate, config, __doc__)
