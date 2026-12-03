"""Generate images with TwinFlow Z-Image-Turbo."""

from pathlib import Path

import torch
from diffusers_patch.z_image.modeling_z_image import ZImage

from tianyi.models.twinflow import run


def load_model(snapshot):
    model = ZImage(str(snapshot), aux_time_embed=True, device=torch.device("cuda"))
    model.transformer.to("cuda")
    return model


if __name__ == "__main__":
    run(load_model, Path(__file__).with_name("config.json"), __doc__)
