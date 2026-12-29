"""Generate images with TwinFlow Z-Image-Turbo on Ascend 910B."""

import torch
from diffusers_patch.z_image.modeling_z_image import ZImage

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.twinflow import run


def load_model(snapshot):
    device = torch.device("npu:0")
    model = ZImage(str(snapshot), aux_time_embed=True, device=device)
    model.transformer.to(device)
    return model


if __name__ == "__main__":
    with cpu_generator():
        run("twinflow_z_image_turbo", load_model, __doc__)
