"""Run Lumina-Next SFT on MetaX C500."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from lumina_next_t2i.utils import cli
from torch.nn.functional import linear

from tianyi.models.lumina_next import load_pipeline
from tianyi.models.lumina_next_sft import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500._philox import philox_words


class LuminaNoise:
    def __init__(self, seed):
        self.seed = seed

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, shape, *, device):
        # The native sampler draws one FP32 latent before casting to BF16.
        first, second = philox_words(self.seed, 0, int(np.prod(shape)))
        radial = first.astype(np.float32) * np.float32(2**-32) + np.float32(2**-33)
        amplitude = np.sqrt(
            -np.float32(2) * np.log(radial.astype(np.float64)).astype(np.float32)
        )
        angle = (
            (second.astype(np.float32).astype(np.float64) + 0.5) * 2**-32 * (2 * np.pi)
        )
        noise = np.sin(angle).astype(np.float32) * amplitude
        return torch.from_numpy(noise.reshape(shape)).to(device=device)


def decode_fp32(decode, latent, *args, **kwargs):
    with torch.autocast("cuda", enabled=False):
        return decode(latent.float(), *args, **kwargs)


def embed_fp32(weight, bias, patches):
    with torch.autocast("cuda", enabled=False):
        return linear(patches.float(), weight, bias).to(patches.dtype)


def configure_pipeline(vae, transformer):
    torch.backends.cuda.matmul.allow_tf32 = False
    vae.decode = partial(decode_fp32, vae.decode)
    layer = transformer.x_embedder
    layer.forward = partial(
        embed_fp32, layer.weight.detach().float(), layer.bias.detach().float()
    )


def sample(prompt, dtype, settings, *components):
    native = cli.torch
    cli.torch = LuminaNoise(settings["infer"]["seed"])
    try:
        return cli.inference(prompt, dtype, settings, *components)
    finally:
        cli.torch = native


if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, configure=configure_pipeline, sample=sample),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
