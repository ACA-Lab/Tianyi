"""Generate images with XLabs FLUX ControlNet Canny on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.xlabs_flux_controlnet_canny import infer
from tianyi.platforms.MUXI_C500.xlabs_flux_ip_adapter.infer import draw_noise

# Match the FP32 frequencies computed by the A100 PyTorch build.
FREQUENCIES = torch.from_file(
    "/opt/tianyi/xflux/omega.f32", size=128, dtype=torch.float32
)


def timestep_embedding(t, dim):
    angles = (1000.0 * t)[:, None].float() * FREQUENCIES.to(t.device)
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(t)


def generate(pipe, request, sampling):
    from src.flux import controlnet, model, xflux_pipeline

    with (
        patch.object(xflux_pipeline, "get_noise", draw_noise),
        patch.object(model, "timestep_embedding", timestep_embedding),
        patch.object(controlnet, "timestep_embedding", timestep_embedding),
    ):
        infer.generate(pipe, request, sampling)


if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
