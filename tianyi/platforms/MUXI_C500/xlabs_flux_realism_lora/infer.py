"""Generate images with XLabs Realism LoRA on MetaX C500."""

import json
from math import ceil, prod
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.models.xlabs_flux_realism_lora.infer import generate, load_models
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def get_noise(num_samples, height, width, device, dtype, seed):
    # XLabs packs the latent grid into 2 × 2 patches.
    shape = (num_samples, 16, 2 * ceil(height / 16), 2 * ceil(width / 16))
    noise = normal(seed, prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(device=device, dtype=dtype)


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    models = load_models(config)
    with patch("src.flux.sampling.get_noise", get_noise):
        for request in requests:
            image = generate(
                *models, request["prompt"], request["seed"], **config["sampling"]
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image.save(output)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    main()
