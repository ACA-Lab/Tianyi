"""Generate a 512 × 512 image from Canny edges with SD3.5 Large on MLU590."""

from pathlib import Path

import numpy as np
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision


class PosteriorNoise:
    def __init__(self):
        self.first = True

    def __call__(self, mean):
        noise = torch.randn_like(mean, memory_format=torch.contiguous_format)
        # The author seeds the denoiser after encoding the control image.
        # Only the first VAE draw in a process has no preceding prompt seed.
        if self.first:
            self.first = False
            return noise
        values, _ = normal_noise(torch.mlu.initial_seed(), mean.numel())
        return torch.from_numpy(values.astype(np.float16)).view_as(mean).to(mean.device)


def main():
    set_precision()
    from tianyi.models.sd35_large_canny import infer

    def load_model(config):
        model = infer.load_model(config)
        model.vae.model.posterior_noise = PosteriorNoise()
        return model

    run_cli(
        load_model,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
