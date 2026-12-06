"""Run Poison on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.poison import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.autoencoder import use_float32_decoder_group_norm


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    torch.backends.cuda.matmul.allow_tf32 = False
    use_float32_decoder_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
