"""Generate comic-book images with Superhero Diffusion on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.superhero_diffusion import infer
from tianyi.platforms.MUXI_C500._philox import prepare_pndm_latents


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    pipe.prepare_latents = partial(prepare_pndm_latents, pipe.prepare_latents)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
