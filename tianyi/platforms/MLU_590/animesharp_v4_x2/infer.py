"""Upscale an RGB image with AnimeSharp V4 RCAN on MLU590."""

import torch
from comfy import model_management

from tianyi.models.animesharp_v4_x2 import infer
from tianyi.models.animesharp_v4_x2.infer import upscale
from tianyi.models.spandrel_sr import main
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "upscale"]


def load_model():
    set_precision()
    model_management.get_torch_device = lambda: torch.device("mlu:0")
    model_management.free_memory = lambda *_args, **_kwargs: None
    return infer.load_model()


if __name__ == "__main__":
    main(load_model, upscale)
