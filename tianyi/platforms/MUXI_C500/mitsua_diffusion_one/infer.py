"""Generate images with Mitsua Diffusion One on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.mitsua_diffusion_one import infer
from tianyi.platforms.MUXI_C500._clip_batch import duplicate_single_clip_input


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = infer.load_pipeline(config)
    duplicate_single_clip_input(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
