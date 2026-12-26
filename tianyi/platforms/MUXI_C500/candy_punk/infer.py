"""Generate images with the CandyPunk embedding on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.candy_punk import infer
from tianyi.platforms.MUXI_C500.chem_punk.infer import load_pipeline as load_sd21


def load_pipeline(config):
    return load_sd21(config, memory_format=torch.contiguous_format)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
