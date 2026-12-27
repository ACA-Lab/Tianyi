"""Keep the Klein 9B denoiser and Ponpoke encoder on one Ascend 910B."""

import torch

from tianyi.models.ponpoke_flux2_klein_9b_text_encoder import infer
from tianyi.platforms.Ascend_910B.klein import generate_images
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def load_pipeline(config, *, device):
    torch.set_num_threads(4)
    return infer.load_pipeline(config, device=device, sequential=False)


if __name__ == "__main__":
    generate_images(
        "ponpoke_flux2_klein_9b_text_encoder", load_pipeline, noise=sfu_noise
    )
