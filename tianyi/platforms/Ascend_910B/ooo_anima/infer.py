"""Generate images with OOO Anima v10 on one Ascend 910B."""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.comfy_anima import generate
from tianyi.models.ooo_anima import infer as anima
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def ancestral_noise(x, seed=None):
    generator = torch.Generator().manual_seed(seed)
    blocks = count()

    def draw(sigma, sigma_next):
        values = sfu_noise(
            x.shape,
            generator=generator,
            device="cpu",
            dtype=x.dtype,
            counter=next(blocks),
        )
        # A unit uniform draw gives a zero radius. Preserve the sampler's positive zero.
        return values.add_(0.0).to(x.device)

    return draw


@torch.inference_mode()
def main():
    use_fp32()
    from comfy.cli_args import args

    args.disable_async_offload = True
    args.use_pytorch_cross_attention = True
    args.disable_xformers = True
    from comfy.k_diffusion import sampling

    config = Path(anima.__file__).with_name("config.json")
    with patch.object(sampling, "default_noise_sampler", ancestral_noise):
        run_cli(anima.load_pipeline, config, __doc__, generate=generate)


if __name__ == "__main__":
    main()
