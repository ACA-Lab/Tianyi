"""Generate reference-conditioned images with XLabs FLUX IP-Adapter on C500."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.xlabs_flux_ip_adapter import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def draw_noise(num_samples, height, width, device, dtype, seed):
    from src.flux.sampling import get_noise

    noise = get_noise(num_samples, height, width, device, dtype, seed)
    values = normal(seed, noise.numel()) + 0.0
    return noise.copy_(torch.from_numpy(values).view_as(noise))


def generate(pipe, request, sampling):
    # XLabs reads the model paths on import, after load_pipeline sets them.
    from src.flux import xflux_pipeline

    with patch.object(xflux_pipeline, "get_noise", draw_noise):
        infer.generate(pipe, request, sampling)


if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
