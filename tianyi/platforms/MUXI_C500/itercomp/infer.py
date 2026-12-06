"""Run IterComp on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.itercomp import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Match Diffusers 0.36 by upcasting the entire VAE for decoding.
    pipe.upcast_vae = partial(pipe.vae.to, dtype=torch.float32)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
